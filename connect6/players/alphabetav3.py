# -*- coding: utf-8 -*-
"""Alpha-Beta AI —— 性能优化版。
改动清单：
1. 叶子估值 O(1)：窗口贡献增量维护 self.score（与原版逐点累加语义严格等价）
2. _single_deltas 一趟窗口遍历同时算出攻/防增量（不再"改计数→算→改回"四趟）
3. singles 截断到 top-K 再配对，避免 O(n^2) 点对爆炸
4. 精确分排序 + TT 存最佳走法并优先试探
5. 浅层节点(depth<=1)用近似分排序，跳过 _pair_delta
"""

import random

from .base import Player
from ..game import EMPTY, BLACK, WHITE

INF = 10 ** 9
EXACT, LOWER, UPPER = 0, 1, 2
DIR4 = ((0, 1), (1, 0), (1, 1), (1, -1))
NEIGH = tuple((dx, dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1) if dx or dy)


class AlphaBetav3AI(Player):
    name = "alphabetav3"

    # 保持原版估值参数不变
    MY_VALUE = (1, 20, 40, 200, 200, 1_000_000)
    OPP_VALUE = (1, 25, 50, 6000, 6000, 1_000_000)
    DEF_W = 1.0

    def __init__(self, depth=8, width=8, top_single=16, seed=20260820):
        self.depth = depth
        self.width = width
        self.top_single = top_single
        self._seed = seed
        rng = random.Random(seed)
        self.zobrist = [[rng.getrandbits(64) for _ in range(3)] for _ in range(361)]
        self.board = [EMPTY] * 361
        self.N = 19
        self.hash = 0
        self.me = EMPTY
        self._me_black = False
        self.tt = {}

        # 预计算窗口
        self.win_slots = []
        self.win_blocked = []
        self.point_windows = []
        self.win_black = []
        self.win_white = []

        # 增量总分（= 原版 _evaluate(self.me)）
        self.score = 0

        # 候选点增量维护
        self.cand_set = set()
        self.cand_ref = []
        self.rc = []

    # ---------------- 对外接口 ----------------
    def get_moves(self, game, color, n_stones):
        self.me = color
        self._me_black = (color == BLACK)
        self._sync(game)
        if n_stones <= 0:
            return []
        if not any(self.board):
            m = game.size // 2
            return [(m, m)] if n_stones == 1 else [(m, m), (m, m + 1)]

        self.tt = {}
        if n_stones == 1:
            singles = self._single_deltas(color, 3 - color)
            if singles:
                return [self._xy(singles[0][2])]
            return [self._xy(self._any_empty())]

        moves = self._ordered_moves(color)
        if not moves:
            e1 = self._any_empty()
            return [self._xy(e1), self._xy(self._any_empty(skip=e1))]

        best, best_v, alpha = None, -INF, -INF
        for mv, exact in moves[:self.width]:
            if exact >= 900000:
                return [self._xy(mv[0]), self._xy(mv[1])]
            self._do(mv, color)
            v = self._ab(self.depth - 1, alpha, INF, 3 - color)
            self._undo(mv, color)
            if v > best_v:
                best_v, best = v, mv
            if v > alpha:
                alpha = v
        return [self._xy(best[0]), self._xy(best[1])]

    # ---------------- 与 Game 同步 ----------------
    def _sync(self, game):
        size = game.size
        n2 = size * size
        if len(self.board) != n2 or not self.win_slots:
            self.N = size
            self.board = [EMPTY] * n2
            rng = random.Random(self._seed)
            self.zobrist = [[rng.getrandbits(64) for _ in range(3)] for _ in range(n2)]
            self.rc = [divmod(i, size) for i in range(n2)]
            self.win_slots, self.win_blocked, self.point_windows = self._build_windows(size)
            self.win_black = [0] * len(self.win_slots)
            self.win_white = [0] * len(self.win_slots)
            self.cand_ref = [0] * n2
        else:
            self.N = size

        b = self.board
        i = 0
        for row in game.grid:
            for v in row:
                b[i] = v
                i += 1

        h = 0
        z = self.zobrist
        for idx in range(n2):
            v = b[idx]
            if v != EMPTY:
                h ^= z[idx][v]
        self.hash = h

        self._rebuild_window_counts()
        self._rebuild_score()
        self._rebuild_candidates()

    def _build_windows(self, N):
        win_slots = []
        win_blocked = []
        point_windows = [[] for _ in range(N * N)]
        seen = {}

        for idx in range(N * N):
            r, c = divmod(idx, N)
            for dx, dy in DIR4:
                for start in range(-5, 1):
                    base_r = r + start * dx
                    base_c = c + start * dy
                    key = (base_r, base_c, dx, dy)

                    if key in seen:
                        wid = seen[key]
                    else:
                        slots = []
                        blocked = False
                        for j in range(6):
                            rr = base_r + j * dx
                            cc = base_c + j * dy
                            if 0 <= rr < N and 0 <= cc < N:
                                slots.append(rr * N + cc)
                            else:
                                slots.append(-1)
                                blocked = True
                        wid = len(win_slots)
                        win_slots.append(tuple(slots))
                        win_blocked.append(1 if blocked else 0)
                        seen[key] = wid

                    point_windows[idx].append(wid)

        return win_slots, win_blocked, point_windows

    def _rebuild_window_counts(self):
        self.win_black = [0] * len(self.win_slots)
        self.win_white = [0] * len(self.win_slots)
        b = self.board
        for wid, slots in enumerate(self.win_slots):
            bc = wc = 0
            for s in slots:
                if s >= 0:
                    if b[s] == BLACK:
                        bc += 1
                    elif b[s] == WHITE:
                        wc += 1
            self.win_black[wid] = bc
            self.win_white[wid] = wc

    def _rebuild_score(self):
        """全量重算一遍窗口总分（仅每回合 _sync 时调用一次）。"""
        contrib = self._window_contrib
        self.score = sum(contrib(wid) for wid in range(len(self.win_slots)))

    def _rebuild_candidates(self):
        self.cand_set.clear()
        self.cand_ref = [0] * (self.N * self.N)
        b = self.board
        rc = self.rc

        for i in range(len(b)):
            if b[i] != EMPTY:
                r, c = rc[i]
                for dx, dy in NEIGH:
                    for dist in (1, 2):
                        nr, nc = r + dx * dist, c + dy * dist
                        if 0 <= nr < self.N and 0 <= nc < self.N:
                            j = nr * self.N + nc
                            if b[j] == EMPTY:
                                self.cand_ref[j] += 1
                                if self.cand_ref[j] == 1:
                                    self.cand_set.add(j)

    # ---------------- 窗口贡献（与原版逐点累加严格等价） ----------------
    def _window_contrib(self, wid):
        """一个窗口对总分（me 视角）的贡献：
        - 纯己方窗口：m 颗己子各计一次 MY[m-1] → m*MY[m-1]
        - 纯对方窗口：e 颗对子各计一次 -OPP[e+k-1] → -e*OPP[e+k-1]
        - 混合窗口：0
        """
        bc = self.win_black[wid]
        wc = self.win_white[wid]
        if self._me_black:
            m, e = bc, wc
        else:
            m, e = wc, bc
        if e == 0:
            k = self.win_blocked[wid]
            if k == 0 and m:
                return m * self.MY_VALUE[m - 1]
            return 0
        if m == 0:
            return -e * self.OPP_VALUE[e + self.win_blocked[wid] - 1]
        return 0

    def _apply_score(self, idx, color, delta):
        """落子(+1)/撤子(-1)时增量维护 self.score。"""
        contrib = self._window_contrib
        score = self.score
        if color == BLACK:
            wb = self.win_black
            for wid in self.point_windows[idx]:
                score -= contrib(wid)
                wb[wid] += delta
                score += contrib(wid)
        else:
            ww = self.win_white
            for wid in self.point_windows[idx]:
                score -= contrib(wid)
                ww[wid] += delta
                score += contrib(wid)
        self.score = score

    # ---------------- 候选与走法 ----------------
    def _candidates(self):
        return self.cand_set

    def _single_deltas(self, color, opp):
        """一趟窗口遍历同时算出：att=己方落此点的道路增益，dfn=对方落此点的道路增益。
        与原版"改计数→算→改回"的结果完全一致。"""
        MY, OPP = self.MY_VALUE, self.OPP_VALUE
        wb, ww, blocked = self.win_black, self.win_white, self.win_blocked
        me_black = (color == BLACK)
        res = []

        for i in self._candidates():
            att = dfn = 0
            for wid in self.point_windows[i]:
                if me_black:
                    m, e, k = wb[wid], ww[wid], blocked[wid]
                else:
                    m, e, k = ww[wid], wb[wid], blocked[wid]
                o = e + k
                # --- 攻：己方视角 delta ---
                if o == 0:
                    att += MY[m] - (MY[m - 1] if m else 0)
                elif m == 0:
                    att += OPP[o - 1]
                # --- 防：对方落此点的视角 delta ---
                om = m + k
                if om == 0:
                    dfn += MY[e] - (MY[e - 1] if e else 0)
                elif e == 0:
                    dfn += OPP[om - 1]
            res.append((att, dfn, i))

        res.sort(key=lambda t: -(t[0] + self.DEF_W * t[1]))
        return res

    def _pair_delta(self, a, b, color):
        """一趟算出双子增量的精确值（含共享窗口的 m→m+2 修正）。"""
        MY, OPP = self.MY_VALUE, self.OPP_VALUE
        blocked = self.win_blocked
        if color == BLACK:
            wb, ww = self.win_black, self.win_white
        else:
            wb, ww = self.win_white, self.win_black

        total = 0
        # a、b 各自单独的增量
        for idx in (a, b):
            for wid in self.point_windows[idx]:
                m = wb[wid]
                o = ww[wid] + blocked[wid]
                if o == 0:
                    total += MY[m] - (MY[m - 1] if m else 0)
                elif m == 0:
                    total += OPP[o - 1]

        # 共享窗口修正：实际是 m→m+2，而两次单点增量按 m→m+1 算了两次
        pb = set(self.point_windows[b])
        for wid in self.point_windows[a]:
            if wid in pb:
                m = wb[wid]
                o = ww[wid] + blocked[wid]
                if o == 0:
                    # 修正 = 2*(MY[m+1] - MY[m])
                    total += 2 * (MY[m + 1] - MY[m])
                # o>0 时：m==0 情形两次单点各加 OPP[o-1]，实际 before=-2*OPP[o-1]→after=0，
                # 恰好相等，无需修正；m>0 情形恒为 0。
        return total

    def _ordered_moves(self, color, shallow=False):
        singles = self._single_deltas(color, 3 - color)
        # 先截断 singles 再配对：排不进前 K 的单点几乎不可能出现在好点对里
        singles = singles[:self.top_single]
        n = len(singles)
        if n < 2:
            return []

        pairs = []
        for i in range(n):
            o1, d1, a = singles[i]
            for j in range(i + 1, n):
                o2, d2, b = singles[j]
                # 元组：(近似排序分, 纯攻分[用于必胜判定], a, b)
                pairs.append((o1 + o2 + self.DEF_W * (d1 + d2), o1 + o2, a, b))

        pairs.sort(key=lambda t: -t[0])
        top = pairs[:max(4 * self.width, 48)]

        if shallow:
            # 浅层：直接用近似分（exact 字段放纯攻分，保证必胜判定不失真）
            return [((a, b), att) for _, att, a, b in top]

        moves = [((a, b), self._pair_delta(a, b, color)) for _, att, a, b in top]
        # 按精确分重排：只影响 [:width] 截断选哪些，估值语义不变，但剪枝率显著提升
        moves.sort(key=lambda t: -t[1])
        return moves

    # ---------------- Alpha-Beta ----------------
    def _ab(self, depth, alpha, beta, color):
        key = (self.hash, color)
        e = self.tt.get(key)
        tt_move = None
        if e is not None:
            if e[1] >= depth:
                v, flag = e[0], e[2]
                if flag == EXACT:
                    return v
                if flag == LOWER:
                    if v > alpha:
                        alpha = v
                elif v < beta:
                    beta = v
                if alpha >= beta:
                    return v
            tt_move = e[3]

        if depth <= 0:
            return self.score  # O(1) 叶子估值

        moves = self._ordered_moves(color, shallow=(depth <= 1))
        if not moves:
            return self.score

        maximizing = (color == self.me)

        # 必胜/必挡阈值判定（等价原版 exact>=800000，且不会因截断而漏掉）
        for _, ex in moves:
            if ex >= 800000:
                return 5_000_000 if maximizing else -5_000_000

        # TT 最佳走法提前（若还在候选里）
        if tt_move is not None:
            for k in range(len(moves)):
                if moves[k][0] == tt_move:
                    if k:
                        moves.insert(0, moves.pop(k))
                    break

        orig_alpha = alpha
        best_v = -INF if maximizing else INF
        best_mv = None

        for mv, exact in moves[:self.width]:
            self._do(mv, color)
            v = self._ab(depth - 1, alpha, beta, 3 - color)
            self._undo(mv, color)

            if maximizing:
                if v > best_v:
                    best_v, best_mv = v, mv
                if v > alpha:
                    alpha = v
            else:
                if v < best_v:
                    best_v, best_mv = v, mv
                if v < beta:
                    beta = v
            if beta <= alpha:
                break

        flag = EXACT
        if best_v <= orig_alpha:
            flag = UPPER
        elif best_v >= beta:
            flag = LOWER
        self.tt[key] = (best_v, depth, flag, best_mv)
        return best_v

    # ---------------- 落子/撤子（Zobrist + 窗口计数 + 总分 + 候选集） ----------------
    def _place_piece(self, idx, color):
        b = self.board
        b[idx] = color

        # 窗口计数 + 总分增量（合并成一个循环）
        self._apply_score(idx, color, 1)

        if idx in self.cand_set:
            self.cand_set.remove(idx)
            self.cand_ref[idx] = 0

        r, c = self.rc[idx]
        for dx, dy in NEIGH:
            for dist in (1, 2):
                nr, nc = r + dx * dist, c + dy * dist
                if 0 <= nr < self.N and 0 <= nc < self.N:
                    j = nr * self.N + nc
                    if b[j] == EMPTY:
                        self.cand_ref[j] += 1
                        if self.cand_ref[j] == 1:
                            self.cand_set.add(j)

    def _remove_piece(self, idx, color):
        b = self.board
        b[idx] = EMPTY

        r, c = self.rc[idx]
        for dx, dy in NEIGH:
            for dist in (1, 2):
                nr, nc = r + dx * dist, c + dy * dist
                if 0 <= nr < self.N and 0 <= nc < self.N:
                    j = nr * self.N + nc
                    if b[j] == EMPTY:
                        self.cand_ref[j] -= 1
                        if self.cand_ref[j] == 0:
                            self.cand_set.discard(j)

        self._apply_score(idx, color, -1)

        cnt = 0
        for dx, dy in NEIGH:
            for dist in (1, 2):
                nr, nc = r + dx * dist, c + dy * dist
                if 0 <= nr < self.N and 0 <= nc < self.N:
                    j = nr * self.N + nc
                    if b[j] != EMPTY:
                        cnt += 1

        if cnt > 0:
            self.cand_ref[idx] = cnt
            self.cand_set.add(idx)
        else:
            self.cand_ref[idx] = 0

    def _do(self, mv, color):
        a, b = mv
        self._place_piece(a, color)
        self._place_piece(b, color)
        z = self.zobrist
        self.hash ^= z[a][color] ^ z[b][color]

    def _undo(self, mv, color):
        a, b = mv
        self._remove_piece(b, color)
        self._remove_piece(a, color)
        z = self.zobrist
        self.hash ^= z[a][color] ^ z[b][color]

    # ---------------- 工具 ----------------
    def _xy(self, idx):
        return divmod(idx, self.N)

    def _any_empty(self, skip=None):
        for i, v in enumerate(self.board):
            if v == EMPTY and i != skip:
                return i
        return 0
