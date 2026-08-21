# -*- coding: utf-8 -*-
"""MCTS
架构 = 战术强制层 + 攻防先验引导的树搜索：
  战术层 1：己方有单子成六点 -> 直接取胜
  战术层 2：己方有两子成六点对 -> 直接取胜
  战术层 3：防守 = 覆盖对方单子胜点 + 两子胜点对（集合覆盖）
  树搜索：节点=落一子；UCT + PUCT 式先验；先验 = 进攻分+0.9×防守分
  模拟：能赢就赢 -> 能堵就堵 -> 邻域防守加权随机；截断用连型评估
  预算：sims 次数上限 + time_limit 秒上限（先到为准）
"""

import math
import random
import time

from .base import Player
from ..game import EMPTY, BLACK, WHITE

DIR4 = ((0, 1), (1, 0), (1, 1), (1, -1))
NEIGH8 = tuple((dx, dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1) if dx or dy)

# 攻防评分表：连子数 -> (活型分, 冲型分)；>=6 记为取胜分
_ATK = {5: (1_000_000, 200_000), 4: (100_000, 20_000), 3: (10_000, 2_000),
        2: (1_000, 200), 1: (100, 20)}
_WIN = 5_000_000
# rollout 截断时的局面评估表
_TWO = {1: 100, 2: 1000, 3: 10_000, 4: 100_000, 5: 1_000_000}
_ONE = {1: 20, 2: 200, 3: 2_000, 4: 20_000, 5: 200_000}
DEF_W = 0.9


class _Node:
    __slots__ = ("parent", "move", "children", "untried",
                 "visits", "wins", "winner", "prior")

    def __init__(self, parent, move):
        self.parent = parent
        self.move = move
        self.children = []
        self.untried = None
        self.visits = 0
        self.wins = 0.0
        self.winner = 0
        self.prior = 0.0


class MCTSAI(Player):
    name = "mcts"

    def __init__(self, sims=100000, time_limit=15, ucb=1.0,
                 rollout_steps=16, max_children=24, prior_w=1.2, seed=None):
        self.sims = int(sims)
        self.time_limit = float(time_limit)
        self.ucb = float(ucb)
        self.rollout_steps = int(rollout_steps)
        self.max_children = int(max_children)
        self.prior_w = float(prior_w)
        self.rng = random.Random(seed)

    # ==================== 对外接口 ====================
    def get_moves(self, game, color, n_stones):
        N = game.size
        board = []
        for row in game.grid:
            board.extend(row)
        if not any(board):
            m = N // 2
            return [(m, m)] if n_stones == 1 else [(m, m), (m, m + 1)]
        if n_stones <= 0:
            return []
        return [divmod(i, N) for i in self._decide(board, color, n_stones, N)]

    def _decide(self, board, color, n_stones, N):
        opp = 3 - color
        # ---- 战术层 1：己方单子成六 ----
        wins = self._winning_points(board, color, N)
        if wins:
            out = list(wins[:n_stones])
            b = board[:]
            for i in out:
                b[i] = color
            while len(out) < n_stones:
                i = self._top_point(b, color, N, exclude=set(out))
                out.append(i)
                b[i] = color
            return out
        # ---- 战术层 2：己方两子成六 ----
        if n_stones == 2:
            pair = self._double_win(board, color, N)
            if pair:
                return list(pair)
        # ---- 战术层 3（核心修复）：防守 = 覆盖对方单子胜点 + 两子胜点对 ----
        singles = self._winning_points(board, opp, N)
        pairs = self._all_double_wins(board, opp, N) if n_stones == 2 else []
        if singles or pairs:
            block = self._blocking_set(singles, pairs, n_stones)
            if len(block) < n_stones:
                b = board[:]
                for i in block:
                    b[i] = color
                return block + self._search(b, color, n_stones - len(block), N)
            return block[:n_stones]
        # ---- 常规：先验引导树搜索 ----
        return self._search(board, color, n_stones, N)

    # ==================== v3 核心：两子成六威胁与集合覆盖防守 ====================
    def _all_double_wins(self, b, color, N):
        """枚举 color 所有(两子成六)点对 [(p, q), ...]。"""
        adj = self._adj_candidates(b, color, N)
        adjset = set(adj)
        wins_at = self._wins_at
        pairs = []
        for p in adj:
            b[p] = color
            # q 候选：对方棋子邻域 ∪ p 的八邻域
            qset = set(adjset)
            px, py = divmod(p, N)
            for dx, dy in NEIGH8:
                nx, ny = px + dx, py + dy
                if 0 <= nx < N and 0 <= ny < N:
                    j = nx * N + ny
                    if b[j] == EMPTY:
                        qset.add(j)
            for q in qset:
                if q != p and b[q] == EMPTY and wins_at(b, q, color, N):
                    pairs.append((p, q))
            b[p] = EMPTY
        return pairs

    def _blocking_set(self, singles, pairs, budget):
        """求 ≤budget 个点，覆盖所有 singles（必堵）与所有 pairs（堵其一）。"""
        forced = list(dict.fromkeys(singles))
        if len(forced) >= budget:
            return forced[:budget]          # 堵不完（必败局面），尽力
        fs = set(forced)
        live = [(p, q) for (p, q) in pairs if p not in fs and q not in fs]
        if live:
            rest = budget - len(forced)
            pts = set()
            for p, q in live:
                pts.add(p)
                pts.add(q)
            # 单点即可覆盖全部威胁？
            cover1 = [pt for pt in pts
                      if all(pt == p or pt == q for p, q in live)]
            if cover1 and rest >= 1:
                forced.append(cover1[0])
            elif rest >= 2:
                # 两点组合覆盖
                cand = sorted(pts)
                found = None
                for i in range(len(cand)):
                    for j in range(i + 1, len(cand)):
                        s = (cand[i], cand[j])
                        if all(p in s or q in s for p, q in live):
                            found = s
                            break
                    if found:
                        break
                if found:
                    forced.extend(found)
                else:
                    forced.append(self._greedy_cover(live))
            else:
                forced.append(self._greedy_cover(live))
        return forced[:budget]

    @staticmethod
    def _greedy_cover(live):
        """覆盖不了全部威胁时，选出现在最多点对中的点（尽力）。"""
        cnt = {}
        for p, q in live:
            cnt[p] = cnt.get(p, 0) + 1
            cnt[q] = cnt.get(q, 0) + 1
        return max(cnt, key=lambda k: cnt[k])

    # ==================== 攻防评分（先验） ====================
    def _atk(self, b, i, pl, N):
        """在空点 i 落 pl 子的进攻分（四方向求和，含成六判定）。"""
        x, y = divmod(i, N)
        s = 0
        for dx, dy in DIR4:
            cnt, oe = 1, 0
            for sgn in (1, -1):
                nx, ny = x + dx * sgn, y + dy * sgn
                while 0 <= nx < N and 0 <= ny < N and b[nx * N + ny] == pl:
                    cnt += 1
                    nx += dx * sgn
                    ny += dy * sgn
                if 0 <= nx < N and 0 <= ny < N and b[nx * N + ny] == EMPTY:
                    oe += 1
            if cnt >= 6:
                s += _WIN
            elif oe == 2:
                s += _ATK[cnt][0]
            elif oe == 1:
                s += _ATK[cnt][1]
        return s

    def _prior(self, b, i, pl, N):
        """综合先验 = 进攻分 + 0.9×防守分。"""
        return self._atk(b, i, pl, N) + DEF_W * self._atk(b, i, 3 - pl, N)

    # ==================== 基础检测 ====================
    def _adj_candidates(self, b, color, N):
        cand = set()
        for i in range(N * N):
            if b[i] == color:
                x, y = divmod(i, N)
                for dx, dy in NEIGH8:
                    nx, ny = x + dx, y + dy
                    if 0 <= nx < N and 0 <= ny < N:
                        j = nx * N + ny
                        if b[j] == EMPTY:
                            cand.add(j)
        return cand

    def _winning_points(self, b, color, N):
        return [c for c in self._adj_candidates(b, color, N)
                if self._wins_at(b, c, color, N)]

    def _double_win(self, b, color, N):
        pr = self._all_double_wins(b, color, N)
        return pr[0] if pr else None

    def _wins_at(self, b, i, pl, N):
        """在空点 i 落 pl 后是否连成 >=6。"""
        x, y = divmod(i, N)
        for dx, dy in DIR4:
            cnt = 1
            nx, ny = x + dx, y + dy
            while 0 <= nx < N and 0 <= ny < N and b[nx * N + ny] == pl:
                cnt += 1
                nx += dx
                ny += dy
            nx, ny = x - dx, y - dy
            while 0 <= nx < N and 0 <= ny < N and b[nx * N + ny] == pl:
                cnt += 1
                nx -= dx
                ny -= dy
            if cnt >= 6:
                return True
        return False

    # ==================== 树搜索 ====================
    def _search(self, board, color, n_stones, N):
        t_end = time.time() + self.time_limit
        root = _Node(None, None)
        pw = self.prior_w
        for _ in range(self.sims):
            if time.time() > t_end:
                break
            node = root
            b = board[:]
            pl, left = color, n_stones
            path = []
            result = None
            while result is None:
                if node.winner:
                    result = (node.winner, None)
                    break
                if node.untried is None:
                    node.untried = self._gen_untried(b, pl, N)
                if node.untried:
                    # ---- 扩展 ----
                    s, idx = node.untried.pop()
                    child = _Node(node, idx)
                    child.prior = s
                    node.children.append(child)
                    b[idx] = pl
                    path.append((child, pl))
                    if self._wins_at(b, idx, pl, N):
                        child.winner = pl
                        result = (pl, None)
                        break
                    if left > 1:
                        left -= 1
                    else:
                        pl, left = 3 - pl, 2
                    result = self._rollout(b, pl, left, N)
                    break
                if not node.children:
                    result = (None, None)
                    break
                # ---- UCT 选择（含先验项）----
                logn = math.log(node.visits + 1)
                best, best_v = None, -1.0
                for ch in node.children:
                    v = (ch.wins / ch.visits
                         + self.ucb * math.sqrt(logn / ch.visits)
                         + pw * min(ch.prior / 100_000.0, 4.0) / (1 + ch.visits))
                    if v > best_v:
                        best_v, best = v, ch
                node = best
                b[node.move] = pl
                path.append((node, pl))
                if node.winner:
                    result = (node.winner, None)
                    break
                if left > 1:
                    left -= 1
                else:
                    pl, left = 3 - pl, 2
            # ---- 回传 ----
            winner, vblack = result
            root.visits += 1
            for nd, mover in path:
                nd.visits += 1
                if winner is not None:
                    nd.wins += 1.0 if mover == winner else 0.0
                elif vblack is None:
                    nd.wins += 0.5
                else:
                    nd.wins += vblack if mover == BLACK else 1.0 - vblack

        ch1 = self._best_child(root)
        if ch1 is None:
            return self._fallback(board, color, n_stones, N)
        if n_stones == 1:
            return [ch1.move]
        ch2 = self._best_child(ch1)
        if ch2 is not None and ch2.visits >= 2:
            return [ch1.move, ch2.move]
        b = board[:]
        b[ch1.move] = color
        return [ch1.move, self._top_point(b, color, N, exclude={ch1.move})]

    def _best_child(self, node):
        best, bk = None, (-1, -1.0)
        for ch in node.children:
            k = (ch.visits, ch.prior)
            if k > bk:
                bk, best = k, ch
        return best

    # ==================== 走法生成（先验排序） ====================
    def _gen_untried(self, b, pl, N):
        """邻域空点按攻防先验降序，返回 [(prior, idx)]（pop 取最优）。"""
        rng = self.rng
        n2 = N * N
        own = [0] * n2
        opp = [0] * n2
        cand = set()
        for i in range(n2):
            c = b[i]
            if c == EMPTY:
                continue
            arr = own if c == pl else opp
            x, y = divmod(i, N)
            for dx, dy in NEIGH8:
                nx, ny = x + dx, y + dy
                if 0 <= nx < N and 0 <= ny < N:
                    j = nx * N + ny
                    if b[j] == EMPTY:
                        arr[j] += 1
                        cand.add(j)
        if not cand:
            return [(0.0, i) for i in range(n2) if b[i] == EMPTY]
        # 邻子数预筛 top48，再精确算攻防先验
        pre = sorted(cand, key=lambda i: -(own[i] * 2 + opp[i] * 3))[:48]
        out = [(self._prior(b, i, pl, N) + rng.random() * 50.0, i) for i in pre]
        out.sort()
        if len(out) > self.max_children:
            del out[:len(out) - self.max_children]
        return out

    def _top_point(self, b, pl, N, exclude=()):
        best, bs = None, -1.0
        for i in self._adj_candidates(b, BLACK, N) | self._adj_candidates(b, WHITE, N):
            if i in exclude or b[i] != EMPTY:
                continue
            s = self._prior(b, i, pl, N)
            if s > bs:
                bs, best = s, i
        if best is not None:
            return best
        for i in range(N * N):
            if b[i] == EMPTY and i not in exclude:
                return i
        return 0

    def _fallback(self, board, color, n_stones, N):
        out = []
        b = board[:]
        for _ in range(n_stones):
            i = self._top_point(b, color, N, exclude=set(out))
            out.append(i)
            b[i] = color
        return out

    # ==================== 随机模拟 ====================
    def _rollout(self, b, pl, left, N):
        rng = self.rng
        n2 = N * N
        adjb = [0] * n2
        adjw = [0] * n2
        cand = set()
        for i in range(n2):
            c = b[i]
            if c == EMPTY:
                continue
            arr = adjb if c == BLACK else adjw
            x, y = divmod(i, N)
            for dx, dy in NEIGH8:
                nx, ny = x + dx, y + dy
                if 0 <= nx < N and 0 <= ny < N:
                    j = nx * N + ny
                    if b[j] == EMPTY:
                        arr[j] += 1
                        cand.add(j)
        if not cand:
            return (None, None)
        wins_at = self._wins_at
        for _ in range(self.rollout_steps):
            opp = 3 - pl
            adjm = adjb if pl == BLACK else adjw
            adjo = adjw if pl == BLACK else adjb
            q = None
            known_win = False
            # 1) 己方一手成六
            for c in cand:
                if adjm[c] and wins_at(b, c, pl, N):
                    q, known_win = c, True
                    break
            # 2) 堵对方一手成六
            if q is None:
                for c in cand:
                    if adjo[c] and wins_at(b, c, opp, N):
                        q = c
                        break
            # 3) 防守加权的邻域随机
            if q is None:
                cl = tuple(cand)
                if len(cl) > 8:
                    bv = -1.0
                    for _ in range(6):
                        t = cl[rng.randrange(len(cl))]
                        v = adjb[t] * 2 + adjw[t] * 3 + rng.random() * 2
                        if v > bv:
                            bv, q = v, t
                else:
                    q = cl[rng.randrange(len(cl))]
            # 落子并维护增量结构
            b[q] = pl
            cand.discard(q)
            x, y = divmod(q, N)
            arr = adjb if pl == BLACK else adjw
            for dx, dy in NEIGH8:
                nx, ny = x + dx, y + dy
                if 0 <= nx < N and 0 <= ny < N:
                    j = nx * N + ny
                    if b[j] == EMPTY:
                        arr[j] += 1
                        cand.add(j)
            if known_win or wins_at(b, q, pl, N):
                return (pl, None)
            if left > 1:
                left -= 1
            else:
                pl, left = 3 - pl, 2
            if not cand:
                return (None, None)
        # 截断：连型启发式评估 -> 黑方胜率
        sb, sw = self._eval_board(b, N)
        d = max(-30.0, min(30.0, (sb - sw) / 25_000.0))
        return (None, 1.0 / (1.0 + math.exp(-d)))

    def _eval_board(self, b, N):
        sb = sw = 0
        for i in range(N * N):
            c = b[i]
            if c == EMPTY:
                continue
            x, y = divmod(i, N)
            s = 0
            for dx, dy in DIR4:
                cnt, open_ends = 1, 0
                for sgn in (1, -1):
                    nx, ny = x + dx * sgn, y + dy * sgn
                    while 0 <= nx < N and 0 <= ny < N:
                        v = b[nx * N + ny]
                        if v == c:
                            cnt += 1
                        else:
                            if v == EMPTY:
                                open_ends += 1
                            break
                        nx += dx * sgn
                        ny += dy * sgn
                if cnt >= 6:
                    s += 1_000_000
                elif open_ends == 2:
                    s += _TWO[cnt]
                elif open_ends == 1:
                    s += _ONE[cnt]
            if c == BLACK:
                sb += s
            else:
                sw += s
        return sb, sw
