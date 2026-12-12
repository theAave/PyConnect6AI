# -*- coding: utf-8 -*-
"""
Alpha-Beta v10 AI —— 架构重构与算法全面升级版。

核心改进（相比 v9）：
1. 仅建棋盘内合法 6 格路（19x19 共 924 条），彻底消除越界窗口被误算为对手棋子的估值 Bug。
2. 数学精确的威胁分析 _analyze_threats（基于 1/2-集合的最小击中集定理）：
   - O(威胁路数) 零模拟直接给出威胁数 t 及全部精确封堵解；
   - 数学保证 t==2 时合法防守至多 4 组，DTSS 防守方 AND 节点全搜不截断 -> 零假必胜误报！
3. 健全的 DTSS 算杀引擎：
   - 带 Zobrist 置换表（超时不写入）；
   - 按对手防守分支数升序排序（1 解优先于 4 解），支持单威胁反击应对（1 子堵 + 1 子反杀）；
   - 攻击生成涵盖 3 路 + 活 2 路一步成活四 + 单子双四交叉点，修复 v7~v9 _findblanks 失效 Bug。
4. 现代 Alpha-Beta 搜索：
   - 迭代加深（ID）+ 期望窗口（Aspiration）+ PVS（NegaScout）+ LMR + Killer/History 启发；
   - 静态/威胁延伸搜索（Quiescence）：叶子 t==2 不再误判 -INF，而是延伸求解直到局面平静；
   - 严格超时回滚机制：超时绝不破坏棋盘状态、绝不污染置换表。
5. 先手感知（Tempo-aware）评估 + 两子协同走法生成（Synergy Pairs）：
   - 估值随当前行棋方对称切换，内置活三交叉点与活二原料特征；
   - 第一子落子后局部重算受影响路点，捕捉“一子造势、二子配合”的组合技。
"""

import random
import time

from .base import Player
from ..game import EMPTY, BLACK, WHITE

INF = 10 ** 9
WIN_SCORE = 50_000_000
EXACT, LOWER, UPPER = 0, 1, 2
DIR4 = ((0, 1), (1, 0), (1, 1), (1, -1))
NEIGH8 = tuple((dx, dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1) if dx or dy)


class _SearchTimeout(Exception):
    """搜索超时中断，用于安全回滚并不污染置换表。"""


class AlphaBetav10AI(Player):
    name = "alphabetav10"

    # 先手感知路估值（借鉴六子棋路估值比例：2 路约占 3 路的 1/4，且高度重视对手 2/3 路积累）
    W_MY = (0, 12, 480, 2100, 8000, 14000, 1_000_000)
    W_OP = (0, 8, 520, 2700, 9000, 16000, 1_000_000)

    # 额外战术特征权重
    CROSS3_MY = 1200         # 己方活三交叉点（一子双四潜力）
    CROSS3_OP = 2200         # 对手活三交叉点（需重点警惕）
    LIVE2_MY = 160           # 己方热点活二（一回合可跃升活四）
    LIVE2_OP = 260           # 对手热点活二
    THREAT1_PEN = 1200       # 被迫单防的先手损失
    THREAT2_PEN = 5500       # 静态延伸耗尽时仍处双防的劣势惩罚

    # DTSS 参数
    DTSS_ATTACK_DEPTHS = (3, 5, 7, 11, 15, 21)
    DTSS_WARN_DEPTHS = (3, 5, 7, 11)
    DTSS_DEF_DEPTHS = (3, 5, 7, 11)
    DTSS_ATK_WIDTH = 12
    DTSS_ATTACK_BUDGET = 0.35
    DTSS_WARN_BUDGET = 0.22

    # 静态延伸最大深度
    MAX_QDEPTH = 4

    def __init__(self, depth=8, width=10, time_limit=10.0,
                 top_single=18, node_width=10, seed=20260820):
        self.max_depth = int(depth)
        self.root_width = int(width)
        self.node_width = int(node_width)
        self.top_single = int(top_single)
        self.time_limit = float(time_limit)
        self._seed = int(seed)

        self.N = 0
        self.n2 = 0
        self.board = []
        self.zobrist = []
        self.zobrist_side = 0
        self.hash = 0
        self.total_stones = 0

        # 合法 6 格路（仅棋盘内）
        self.road_slots = []
        self.point_roads = []
        self.point_neigh = []
        self.pos_w = []
        self.rc = []

        self.rb = []
        self.rw = []
        self.buckets = [[[] for _ in range(7)] for _ in range(7)]
        self.rslot = []

        # 增量位置偏置（黑正白负）与候选点集合
        self.pos_diff = 0
        self.cand_set = set()
        self.cand_ref = []

        # 搜索状态
        self.tt = {}
        self.dtss_tt = {}
        self.killers = {}
        self.history = {}
        self._t0 = 0.0
        self._deadline = 0.0
        self._dtss_deadline = 0.0
        self._nodes = 0
        self._dtss_nodes = 0
        self._dtss_timed_out = False

    # ==================== 几何初始化与同步 ====================
    def _init_geometry(self, N):
        n2 = N * N
        self.N = N
        self.n2 = n2
        self.board = [EMPTY] * n2
        self.rc = [divmod(i, N) for i in range(n2)]

        rng = random.Random(self._seed)
        self.zobrist = [[rng.getrandbits(64) for _ in range(3)] for _ in range(n2)]
        self.zobrist_side = rng.getrandbits(64)

        # 中心权重（引导开局占据中腹，打破同分僵局）
        mid = (N - 1) / 2.0
        max_d = max(mid, 1.0)
        pos_w = [0] * n2
        for i in range(n2):
            r, c = self.rc[i]
            d = max(abs(r - mid), abs(c - mid)) / max_d
            pos_w[i] = int(round((1.0 - d) * 24))
        self.pos_w = pos_w

        # 仅构建完全在棋盘内的合法 6 格路
        road_slots = []
        point_roads = [[] for _ in range(n2)]
        for r in range(N):
            for c in range(N):
                for dr, dc in DIR4:
                    er = r + 5 * dr
                    ec = c + 5 * dc
                    if 0 <= er < N and 0 <= ec < N:
                        rid = len(road_slots)
                        slots = tuple((r + k * dr) * N + (c + k * dc) for k in range(6))
                        road_slots.append(slots)
                        for s in slots:
                            point_roads[s].append(rid)
        self.road_slots = road_slots
        self.point_roads = [tuple(pr) for pr in point_roads]

        # 预计算 8 方向 1~2 步邻域
        point_neigh = []
        for i in range(n2):
            r, c = self.rc[i]
            nb = []
            for dr, dc in NEIGH8:
                for dist in (1, 2):
                    nr, nc = r + dr * dist, c + dc * dist
                    if 0 <= nr < N and 0 <= nc < N:
                        nb.append(nr * N + nc)
            point_neigh.append(tuple(nb))
        self.point_neigh = point_neigh

        n_roads = len(road_slots)
        self.rb = [0] * n_roads
        self.rw = [0] * n_roads
        self.rslot = [-1] * n_roads
        self.cand_ref = [0] * n2

    def _sync(self, game):
        N = game.size
        if N != self.N:
            self._init_geometry(N)

        b = self.board
        n2 = self.n2
        z = self.zobrist
        pw = self.pos_w

        h = 0
        pos_diff = 0
        total = 0
        i = 0
        for row in game.grid:
            for v in row:
                b[i] = v
                if v != EMPTY:
                    h ^= z[i][v]
                    total += 1
                    pos_diff += pw[i] if v == BLACK else -pw[i]
                i += 1
        self.hash = h
        self.pos_diff = pos_diff
        self.total_stones = total

        # 重建路分桶
        n_roads = len(self.road_slots)
        rb = [0] * n_roads
        rw = [0] * n_roads
        buckets = [[[] for _ in range(7)] for _ in range(7)]
        rslot = [-1] * n_roads
        for rid, slots in enumerate(self.road_slots):
            bc = wc = 0
            for s in slots:
                v = b[s]
                if v == BLACK:
                    bc += 1
                elif v == WHITE:
                    wc += 1
            rb[rid] = bc
            rw[rid] = wc
            bk = buckets[bc][wc]
            rslot[rid] = len(bk)
            bk.append(rid)
        self.rb = rb
        self.rw = rw
        self.buckets = buckets
        self.rslot = rslot

        # 重建候选集
        cand_set = set()
        cand_ref = [0] * n2
        p_neigh = self.point_neigh
        for idx in range(n2):
            if b[idx] != EMPTY:
                for j in p_neigh[idx]:
                    if b[j] == EMPTY:
                        cand_ref[j] += 1
                        if cand_ref[j] == 1:
                            cand_set.add(j)
        self.cand_set = cand_set
        self.cand_ref = cand_ref

    # ==================== 增量棋盘维护 ====================
    def _place_stone(self, idx, color):
        self.board[idx] = color
        self.hash ^= self.zobrist[idx][color]
        self.total_stones += 1
        self.pos_diff += self.pos_w[idx] if color == BLACK else -self.pos_w[idx]

        rb, rw = self.rb, self.rw
        buckets, rslot = self.buckets, self.rslot
        if color == BLACK:
            for rid in self.point_roads[idx]:
                b0, w0 = rb[rid], rw[rid]
                bk = buckets[b0][w0]
                sl = rslot[rid]
                last = bk.pop()
                if sl < len(bk):
                    bk[sl] = last
                    rslot[last] = sl
                b1 = b0 + 1
                rb[rid] = b1
                bk2 = buckets[b1][w0]
                rslot[rid] = len(bk2)
                bk2.append(rid)
        else:
            for rid in self.point_roads[idx]:
                b0, w0 = rb[rid], rw[rid]
                bk = buckets[b0][w0]
                sl = rslot[rid]
                last = bk.pop()
                if sl < len(bk):
                    bk[sl] = last
                    rslot[last] = sl
                w1 = w0 + 1
                rw[rid] = w1
                bk2 = buckets[b0][w1]
                rslot[rid] = len(bk2)
                bk2.append(rid)

        cand_set = self.cand_set
        cand_ref = self.cand_ref
        if idx in cand_set:
            cand_set.remove(idx)
        cand_ref[idx] = 0
        b = self.board
        for j in self.point_neigh[idx]:
            if b[j] == EMPTY:
                c = cand_ref[j] + 1
                cand_ref[j] = c
                if c == 1:
                    cand_set.add(j)

    def _remove_stone(self, idx, color):
        b = self.board
        b[idx] = EMPTY
        self.hash ^= self.zobrist[idx][color]
        self.total_stones -= 1
        self.pos_diff -= self.pos_w[idx] if color == BLACK else -self.pos_w[idx]

        cand_set = self.cand_set
        cand_ref = self.cand_ref
        cnt = 0
        for j in self.point_neigh[idx]:
            if b[j] == EMPTY:
                c = cand_ref[j] - 1
                cand_ref[j] = c
                if c == 0:
                    cand_set.discard(j)
            else:
                cnt += 1
        cand_ref[idx] = cnt
        if cnt > 0:
            cand_set.add(idx)

        rb, rw = self.rb, self.rw
        buckets, rslot = self.buckets, self.rslot
        if color == BLACK:
            for rid in self.point_roads[idx]:
                b0, w0 = rb[rid], rw[rid]
                bk = buckets[b0][w0]
                sl = rslot[rid]
                last = bk.pop()
                if sl < len(bk):
                    bk[sl] = last
                    rslot[last] = sl
                b1 = b0 - 1
                rb[rid] = b1
                bk2 = buckets[b1][w0]
                rslot[rid] = len(bk2)
                bk2.append(rid)
        else:
            for rid in self.point_roads[idx]:
                b0, w0 = rb[rid], rw[rid]
                bk = buckets[b0][w0]
                sl = rslot[rid]
                last = bk.pop()
                if sl < len(bk):
                    bk[sl] = last
                    rslot[last] = sl
                w1 = w0 - 1
                rw[rid] = w1
                bk2 = buckets[b0][w1]
                rslot[rid] = len(bk2)
                bk2.append(rid)

    def _do(self, mv, color):
        self._place_stone(mv[0], color)
        self._place_stone(mv[1], color)

    def _undo(self, mv, color):
        self._remove_stone(mv[1], color)
        self._remove_stone(mv[0], color)

    def _sim_place(self, idx, color):
        """轻量落子：仅更新 board 与路分桶，供威胁检测与协同探测使用。"""
        self.board[idx] = color
        rb, rw = self.rb, self.rw
        buckets, rslot = self.buckets, self.rslot
        if color == BLACK:
            for rid in self.point_roads[idx]:
                b0, w0 = rb[rid], rw[rid]
                bk = buckets[b0][w0]
                sl = rslot[rid]
                last = bk.pop()
                if sl < len(bk):
                    bk[sl] = last
                    rslot[last] = sl
                b1 = b0 + 1
                rb[rid] = b1
                bk2 = buckets[b1][w0]
                rslot[rid] = len(bk2)
                bk2.append(rid)
        else:
            for rid in self.point_roads[idx]:
                b0, w0 = rb[rid], rw[rid]
                bk = buckets[b0][w0]
                sl = rslot[rid]
                last = bk.pop()
                if sl < len(bk):
                    bk[sl] = last
                    rslot[last] = sl
                w1 = w0 + 1
                rw[rid] = w1
                bk2 = buckets[b0][w1]
                rslot[rid] = len(bk2)
                bk2.append(rid)

    def _sim_undo(self, idx, color):
        self.board[idx] = EMPTY
        rb, rw = self.rb, self.rw
        buckets, rslot = self.buckets, self.rslot
        if color == BLACK:
            for rid in self.point_roads[idx]:
                b0, w0 = rb[rid], rw[rid]
                bk = buckets[b0][w0]
                sl = rslot[rid]
                last = bk.pop()
                if sl < len(bk):
                    bk[sl] = last
                    rslot[last] = sl
                b1 = b0 - 1
                rb[rid] = b1
                bk2 = buckets[b1][w0]
                rslot[rid] = len(bk2)
                bk2.append(rid)
        else:
            for rid in self.point_roads[idx]:
                b0, w0 = rb[rid], rw[rid]
                bk = buckets[b0][w0]
                sl = rslot[rid]
                last = bk.pop()
                if sl < len(bk):
                    bk[sl] = last
                    rslot[last] = sl
                w1 = w0 - 1
                rw[rid] = w1
                bk2 = buckets[b0][w1]
                rslot[rid] = len(bk2)
                bk2.append(rid)

    # ==================== 精确威胁分析与一手胜 ====================
    def _can_win(self, color):
        """若 color 方存在 5 路或 4 路，返回一手成六的二元组 (s1, s2)；否则 None。"""
        bk = self.buckets
        fiveL, fourL = (bk[5][0], bk[4][0]) if color == BLACK else (bk[0][5], bk[0][4])
        if not fiveL and not fourL:
            return None
        b = self.board
        rslots = self.road_slots
        if fiveL:
            for s in rslots[fiveL[-1]]:
                if b[s] == EMPTY:
                    s1 = s
                    break
            else:
                return None
            # 找任意第二个空点（优先邻近空点）
            for nb in self.point_neigh[s1]:
                if b[nb] == EMPTY:
                    return (s1, nb)
            s2 = self._any_empty(skip=s1)
            return (s1, s2)
        # 4 路：恰好 2 个空点
        s1 = s2 = -1
        for s in rslots[fourL[-1]]:
            if b[s] == EMPTY:
                if s1 < 0:
                    s1 = s
                else:
                    s2 = s
                    break
        if s1 >= 0 and s2 >= 0:
            return (s1, s2)
        return None

    def _has_win(self, color):
        """O(1) 判定 color 能否一手成六。"""
        bk = self.buckets
        if color == BLACK:
            return bool(bk[5][0] or bk[4][0])
        return bool(bk[0][5] or bk[0][4])

    def _analyze_threats(self, defender):
        """精确分析对手对 defender 构成的威胁数 t (0/1/2/3) 与全部精确封堵解。

        基于 1/2-集合最小击中集定理，零模拟、O(威胁路数)：
        - t == 0: 返回 (0, ())
        - t == 1: 返回 (1, (b1, ...))  —— 1~2 个可单子清零的封堵点
        - t == 2: 返回 (2, ((u1, v1), ...)) —— 完整精确的双子封堵对（数学保证 <= 4 组！）
        - t == 3: 返回 (3, ())  —— 2 子无法全堵（必败态）
        """
        bk = self.buckets
        if defender == BLACK:
            fourL, fiveL = bk[0][4], bk[0][5]
        else:
            fourL, fiveL = bk[4][0], bk[5][0]
        if not fourL and not fiveL:
            return 0, ()

        b = self.board
        rslots = self.road_slots

        # 1) 收集全部 5 路的唯一必堵点
        forced = set()
        for rid in fiveL:
            for s in rslots[rid]:
                if b[s] == EMPTY:
                    forced.add(s)
                    break
            if len(forced) >= 3:
                return 3, ()

        # 2) 收集未被 forced 覆盖的 4 路空点对
        pairs4 = []
        for rid in fourL:
            a = -1
            for s in rslots[rid]:
                if b[s] == EMPTY:
                    if a < 0:
                        a = s
                    else:
                        if a not in forced and s not in forced:
                            pairs4.append((a, s))
                        break

        nf = len(forced)
        if nf == 2:
            if pairs4:
                return 3, ()
            u, v = tuple(forced)
            return 2, ((u, v) if u < v else (v, u),)

        if nf == 1:
            u = next(iter(forced))
            if not pairs4:
                return 1, (u,)
            a0, b0 = pairs4[0]
            out = []
            for cand in (a0, b0):
                ok = True
                for x, y in pairs4:
                    if cand != x and cand != y:
                        ok = False
                        break
                if ok:
                    out.append((u, cand) if u < cand else (cand, u))
            if out:
                return 2, tuple(out)
            return 3, ()

        # nf == 0，全部是 4 路
        a0, b0 = pairs4[0]
        b1 = []
        ok_a = ok_b = True
        for x, y in pairs4:
            if ok_a and a0 != x and a0 != y:
                ok_a = False
            if ok_b and b0 != x and b0 != y:
                ok_b = False
            if not ok_a and not ok_b:
                break
        if ok_a:
            b1.append(a0)
        if ok_b:
            b1.append(b0)
        if b1:
            return 1, tuple(b1)

        # t >= 2：求所有 2-击中集（至多 4 组）
        pairs2 = []
        seen = set()
        for x in (a0, b0):
            rem = [p for p in pairs4 if x != p[0] and x != p[1]]
            c0, d0 = rem[0]
            for y in (c0, d0):
                ok = True
                for u, v in rem:
                    if y != u and y != v:
                        ok = False
                        break
                if ok:
                    mv = (x, y) if x < y else (y, x)
                    if mv not in seen:
                        seen.add(mv)
                        pairs2.append(mv)
        if pairs2:
            return 2, tuple(pairs2)
        return 3, ()

    def _many_threats_best_pairs(self, defender, limit=4):
        """t >= 3 必败时的顽强抵抗：选覆盖威胁路（优先 5 路）最多的两子组合。"""
        bk = self.buckets
        fourL, fiveL = (bk[0][4], bk[0][5]) if defender == BLACK else (bk[4][0], bk[5][0])
        b = self.board
        rslots = self.road_slots
        cnt = {}
        for rid in fiveL:
            for s in rslots[rid]:
                if b[s] == EMPTY:
                    cnt[s] = cnt.get(s, 0) + 5
        for rid in fourL:
            for s in rslots[rid]:
                if b[s] == EMPTY:
                    cnt[s] = cnt.get(s, 0) + 1
        pts = sorted(cnt, key=lambda p: -cnt[p])[:8]
        out = []
        for i in range(len(pts)):
            for j in range(i + 1, len(pts)):
                a, c = pts[i], pts[j]
                out.append((a, c) if a < c else (c, a))
                if len(out) >= limit:
                    return out
        return out

    # ==================== 评估函数（先手感知 + 战术特征） ====================
    def _count_tactical_features(self, color):
        """统计 color 方的活三交叉点数（一子双四）和热点活二数（两子活四原料）。"""
        bk = self.buckets
        r3, r2 = (bk[3][0], bk[2][0]) if color == BLACK else (bk[0][3], bk[0][2])
        b = self.board
        rslots = self.road_slots

        cross3 = 0
        if len(r3) >= 2:
            c3 = {}
            for rid in r3:
                for s in rslots[rid]:
                    if b[s] == EMPTY:
                        nv = c3.get(s, 0) + 1
                        c3[s] = nv
                        if nv == 2:
                            cross3 += 1

        live2 = 0
        if len(r2) >= 2:
            c2 = {}
            for rid in r2:
                for s in rslots[rid]:
                    if b[s] == EMPTY:
                        nv = c2.get(s, 0) + 1
                        c2[s] = nv
                        if nv == 3:
                            live2 += 1
        return cross3, live2

    def _evaluate_quiet(self, mover, t_self=0):
        """从当前行棋方 mover 视角的静态局面评估（供子类 NNUE 覆盖）。"""
        bk = self.buckets
        wm, wo = self.W_MY, self.W_OP
        if mover == BLACK:
            score = (
                len(bk[1][0]) * wm[1] + len(bk[2][0]) * wm[2]
                + len(bk[3][0]) * wm[3] + len(bk[4][0]) * wm[4] + len(bk[5][0]) * wm[5]
                - len(bk[0][1]) * wo[1] - len(bk[0][2]) * wo[2]
                - len(bk[0][3]) * wo[3] - len(bk[0][4]) * wo[4] - len(bk[0][5]) * wo[5]
                + self.pos_diff
            )
        else:
            score = (
                len(bk[0][1]) * wm[1] + len(bk[0][2]) * wm[2]
                + len(bk[0][3]) * wm[3] + len(bk[0][4]) * wm[4] + len(bk[0][5]) * wm[5]
                - len(bk[1][0]) * wo[1] - len(bk[2][0]) * wo[2]
                - len(bk[3][0]) * wo[3] - len(bk[4][0]) * wo[4] - len(bk[5][0]) * wo[5]
                - self.pos_diff
            )

        my_c3, my_l2 = self._count_tactical_features(mover)
        op_c3, op_l2 = self._count_tactical_features(3 - mover)
        score += (my_c3 * self.CROSS3_MY - op_c3 * self.CROSS3_OP
                  + my_l2 * self.LIVE2_MY - op_l2 * self.LIVE2_OP)
        if t_self == 1:
            score -= self.THREAT1_PEN
        elif t_self >= 2:
            score -= self.THREAT2_PEN
        return score

    # ==================== 单点/组合打分与协同走法生成 ====================
    def _single_point_score(self, idx, color):
        """单点综合攻防增量（一趟遍历经过 idx 的合法路，无模拟开销）。"""
        rb, rw = self.rb, self.rw
        wm, wo = self.W_MY, self.W_OP
        is_black = (color == BLACK)
        s = self.pos_w[idx]
        for rid in self.point_roads[idx]:
            b0, w0 = rb[rid], rw[rid]
            m, e = (b0, w0) if is_black else (w0, b0)
            if e == 0:
                s += wm[m + 1] - wm[m]
            elif m == 0:
                s += wo[e]
        return s

    def _rank_singles(self, color):
        """对 cand_set 所有空点按单点攻防增量降序排列，返回 [(score, idx), ...]。"""
        rb, rw = self.rb, self.rw
        wm, wo = self.W_MY, self.W_OP
        pw = self.pos_w
        pr = self.point_roads
        is_black = (color == BLACK)
        res = []
        for idx in self.cand_set:
            s = pw[idx]
            for rid in pr[idx]:
                b0, w0 = rb[rid], rw[rid]
                m, e = (b0, w0) if is_black else (w0, b0)
                if e == 0:
                    s += wm[m + 1] - wm[m]
                elif m == 0:
                    s += wo[e]
            res.append((s, idx))
        res.sort(key=lambda t: -t[0])
        return res

    def _pair_delta(self, a, b, color):
        """两子组合的精确路分增量（含共享路的 m -> m+2 协同加成）。"""
        rb, rw = self.rb, self.rw
        wm, wo = self.W_MY, self.W_OP
        is_black = (color == BLACK)
        ra = self.point_roads[a]
        rb_list = self.point_roads[b]

        total = self.pos_w[a] + self.pos_w[b]
        for rid in ra:
            b0, w0 = rb[rid], rw[rid]
            m, e = (b0, w0) if is_black else (w0, b0)
            if e == 0:
                total += wm[m + 1] - wm[m]
            elif m == 0:
                total += wo[e]
        for rid in rb_list:
            b0, w0 = rb[rid], rw[rid]
            m, e = (b0, w0) if is_black else (w0, b0)
            if e == 0:
                total += wm[m + 1] - wm[m]
            elif m == 0:
                total += wo[e]

        # 共享路修正
        set_b = set(rb_list)
        for rid in ra:
            if rid in set_b:
                b0, w0 = rb[rid], rw[rid]
                m, e = (b0, w0) if is_black else (w0, b0)
                if e == 0:
                    # 两次单点计了 2*(wm[m+1]-wm[m])，实际应为 wm[m+2]-wm[m]
                    total += wm[m + 2] + wm[m] - 2 * wm[m + 1]
                elif m == 0:
                    # 两次单点都计了 +wo[e]，实际堵一次就够，扣除重复计分
                    total -= wo[e]
        return total

    def _gen_moves(self, color, ply=0, tt_move=None, include_synergy=True):
        """按威胁等级生成合法且高质量的候选走法列表 [(a, b), ...]。"""
        t, blocks = self._analyze_threats(color)
        if t == 2:
            # 数学保证至多 4 组，按局部增量与 TT/History 排序
            pairs = list(blocks)
            scored = [(self._pair_delta(a, b, color) + (500_000 if (a, b) == tt_move else 0), (a, b))
                      for a, b in pairs]
            scored.sort(key=lambda x: -x[0])
            return [mv for _, mv in scored], 2

        if t >= 3:
            pairs = self._many_threats_best_pairs(color, limit=4)
            return pairs, 3

        singles = self._rank_singles(color)
        if not singles:
            return [], t

        if t == 1:
            # 1~2 个必堵点 + 局部最优发展点（含落必堵点后的局部协同点）
            cand_pairs = []
            seen = set()
            top_dev = [idx for _, idx in singles[:self.top_single]]
            for blk in blocks:
                # 基础发展点配对
                for p in top_dev:
                    if p != blk:
                        mv = (blk, p) if blk < p else (p, blk)
                        if mv not in seen:
                            seen.add(mv)
                            cand_pairs.append(mv)
                # 协同探测：落完必堵点后同路点可能一跃成为活四/活三
                if include_synergy:
                    self._sim_place(blk, color)
                    local_pts = set()
                    for rid in self.point_roads[blk]:
                        for s in self.road_slots[rid]:
                            if self.board[s] == EMPTY:
                                local_pts.add(s)
                    local_scored = [(self._single_point_score(s, color), s) for s in local_pts]
                    self._sim_undo(blk, color)
                    local_scored.sort(key=lambda x: -x[0])
                    for _, p in local_scored[:5]:
                        mv = (blk, p) if blk < p else (p, blk)
                        if mv not in seen:
                            seen.add(mv)
                            cand_pairs.append(mv)
            return self._sort_moves(cand_pairs, color, ply, tt_move), 1

        # t == 0：自由行棋 = top 单点配对 + 两子协同探测 + 精选双威胁攻击
        n = min(len(singles), self.top_single)
        if n < 2:
            return [], 0

        cand_pairs = []
        seen = set()
        # 1) TT 走法 & Killer 走法优先放入（若合法）
        b = self.board
        if tt_move is not None and b[tt_move[0]] == EMPTY and b[tt_move[1]] == EMPTY:
            mv = tt_move if tt_move[0] < tt_move[1] else (tt_move[1], tt_move[0])
            seen.add(mv)
            cand_pairs.append(mv)
        for km in self.killers.get(ply, ()):
            if b[km[0]] == EMPTY and b[km[1]] == EMPTY:
                mv = km if km[0] < km[1] else (km[1], km[0])
                if mv not in seen:
                    seen.add(mv)
                    cand_pairs.append(mv)

        # 2) Top 单点两两配对（先用单点分预筛，避免无谓计算）
        top_pts = [singles[i][1] for i in range(n)]
        approx = []
        for i in range(n):
            s1, a = singles[i]
            for j in range(i + 1, n):
                s2, c = singles[j]
                approx.append((s1 + s2, a, c))
        approx.sort(key=lambda x: -x[0])
        for _, a, c in approx[:max(self.root_width * 4, 40)]:
            mv = (a, c) if a < c else (c, a)
            if mv not in seen:
                seen.add(mv)
                cand_pairs.append(mv)

        # 3) 两子协同（Synergy）：仅浅层对前 6 个强点做落子后局部重算
        if include_synergy:
            for a in top_pts[:6]:
                self._sim_place(a, color)
                local_pts = set()
                for rid in self.point_roads[a]:
                    for s in self.road_slots[rid]:
                        if b[s] == EMPTY:
                            local_pts.add(s)
                local_scored = [(self._single_point_score(s, color), s) for s in local_pts]
                self._sim_undo(a, color)
                local_scored.sort(key=lambda x: -x[0])
                for _, c in local_scored[:3]:
                    mv = (a, c) if a < c else (c, a)
                    if mv not in seen:
                        seen.add(mv)
                        cand_pairs.append(mv)

        return self._sort_moves(cand_pairs, color, ply, tt_move), 0

    def _sort_moves(self, pairs, color, ply, tt_move):
        killers = self.killers.get(ply, ())
        hist = self.history
        scored = []
        for mv in pairs:
            if mv == tt_move:
                sc = 10 ** 9
            else:
                sc = self._pair_delta(mv[0], mv[1], color)
                if mv in killers:
                    sc += 4000
                h = hist.get(mv)
                if h:
                    sc += min(h, 3000)
            scored.append((sc, mv))
        scored.sort(key=lambda x: -x[0])
        return [mv for _, mv in scored]

    # ==================== 健全 DTSS 算杀引擎（带 TT、零假必胜） ====================
    def _two_threats_attack_moves(self, mover, forced_single_blocks=None):
        """生成所有真双威胁/三威胁走法。

        返回按对手防守分支数升序排列的列表 [(opp_reply_cnt, delta, (a, b)), ...]：
        - opp_reply_cnt == 0 表示 t(opp) >= 3（对手无法防 -> 立即必胜！）；
        - opp_reply_cnt in 1..4 表示精确的 t(opp) == 2 防守解数量。
        """
        bk = self.buckets
        r3, r2 = (bk[3][0], bk[2][0]) if mover == BLACK else (bk[0][3], bk[0][2])
        b = self.board
        rslots = self.road_slots

        c3 = {}
        for rid in r3:
            for s in rslots[rid]:
                if b[s] == EMPTY:
                    c3[s] = c3.get(s, 0) + 1
        c2 = {}
        for rid in r2:
            for s in rslots[rid]:
                if b[s] == EMPTY:
                    c2[s] = c2.get(s, 0) + 1

        # 攻击原料候选点：3 路空点 + 热点 2 路空点（可一步成活四）
        pts3 = sorted(c3, key=lambda p: -(c3[p] * 10 + c2.get(p, 0)))[:18]
        pts2 = [p for p in sorted(c2, key=lambda p: -c2[p]) if p not in c3 and c2[p] >= 2][:12]
        pool = pts3 + pts2
        if len(pool) < 2 and not forced_single_blocks:
            return []

        opp = 3 - mover
        if mover == BLACK:
            my4, my5 = bk[4][0], bk[5][0]
        else:
            my4, my5 = bk[0][4], bk[0][5]

        # 构造待测点对
        test_pairs = []
        seen = set()
        if forced_single_blocks is not None:
            # 应对对手单威胁反击：一子必堵 + 另一子继续造双威胁
            for blk in forced_single_blocks:
                for p in pool:
                    if p != blk:
                        mv = (blk, p) if blk < p else (p, blk)
                        if mv not in seen:
                            seen.add(mv)
                            test_pairs.append(mv)
        else:
            npool = len(pool)
            for i in range(npool):
                a = pool[i]
                for j in range(i + 1, npool):
                    c = pool[j]
                    mv = (a, c) if a < c else (c, a)
                    if mv not in seen:
                        seen.add(mv)
                        test_pairs.append(mv)
            # 若存在单子双四交叉点（c3 >= 2），与额外高价值点配对以冲三威胁
            forks = [p for p in pts3 if c3[p] >= 2][:4]
            if forks:
                extras = [idx for _, idx in self._rank_singles(mover)[:6]]
                for f in forks:
                    for e in extras:
                        if e != f:
                            mv = (f, e) if f < e else (e, f)
                            if mv not in seen:
                                seen.add(mv)
                                test_pairs.append(mv)

        out = []
        for a, c in test_pairs:
            self._sim_place(a, mover)
            self._sim_place(c, mover)
            if len(my4) + len(my5) >= 2:
                t_opp, opp_blocks = self._analyze_threats(opp)
                if t_opp >= 3:
                    self._sim_undo(c, mover)
                    self._sim_undo(a, mover)
                    # 三威胁直接必胜（排在最前）
                    return [(0, 10 ** 9, (a, c))]
                if t_opp == 2:
                    self._sim_undo(c, mover)
                    self._sim_undo(a, mover)
                    out.append((len(opp_blocks), self._pair_delta(a, c, mover), (a, c)))
                    continue
            self._sim_undo(c, mover)
            self._sim_undo(a, mover)

        # 防守分支越少越优先（1 解 > 2 解 > 3 解 > 4 解），同分支数按增量降序
        out.sort(key=lambda x: (x[0], -x[1]))
        return out

    def _run_dtss(self, depth, mover, attacker):
        """对外调用健全 DTSS。返回 (won: bool, winning_first_move_or_None, timed_out: bool)。"""
        self._dtss_timed_out = False
        self._dtss_nodes = 0
        won, best_mv = self._dtss(depth, mover, attacker, is_root=True)
        return won, best_mv, self._dtss_timed_out

    def _dtss(self, depth, mover, attacker, is_root=False):
        """健全的双威胁空间搜索（AND-OR 树 + Zobrist TT）。
        严格保证：只有未超时且防守方所有分支全被击穿时才返回 True，绝无假必胜！
        """
        self._dtss_nodes += 1
        if (self._dtss_nodes & 31) == 0 and time.perf_counter() >= self._dtss_deadline:
            self._dtss_timed_out = True
            return False, None

        if depth <= 0:
            return False, None

        tt_key = (self.hash, mover, attacker)
        entry = self.dtss_tt.get(tt_key)
        if entry is not None:
            e_won, e_depth, e_mv = entry
            if e_won:
                return True, e_mv
            if e_depth >= depth:
                return False, None

        if mover != attacker:
            # ---- 防守方（AND 节点）：所有合法防守均失败，攻击方才算胜 ----
            if self._has_win(mover):
                return False, None
            t, blocks = self._analyze_threats(mover)
            if t >= 3:
                return True, None
            if t <= 1:
                return False, None
            # 数学保证 len(blocks) <= 4：全部检查，绝不截断！
            defs = list(blocks)
            if len(defs) > 1:
                defs.sort(key=lambda m: -self._pair_delta(m[0], m[1], mover))
            for mv in defs:
                self._do(mv, mover)
                flag, _ = self._dtss(depth - 1, 3 - mover, attacker)
                self._undo(mv, mover)
                if self._dtss_timed_out:
                    return False, None
                if not flag:
                    self.dtss_tt[tt_key] = (False, depth, None)
                    return False, None
            self.dtss_tt[tt_key] = (True, depth, None)
            return True, None
        else:
            # ---- 攻击方（OR 节点）：只要找到一条必胜线即可 ----
            win_mv = self._can_win(attacker)
            if win_mv is not None:
                return True, win_mv

            t_self, self_blocks = self._analyze_threats(attacker)
            if t_self >= 2:
                return False, None

            atks = self._two_threats_attack_moves(
                attacker, forced_single_blocks=self_blocks if t_self == 1 else None
            )
            if not atks:
                self.dtss_tt[tt_key] = (False, depth, None)
                return False, None

            for reply_cnt, _, mv in atks[:self.DTSS_ATK_WIDTH]:
                if reply_cnt == 0:
                    # 确认对方不能一手反杀
                    self._do(mv, attacker)
                    opp_win = self._has_win(3 - attacker)
                    self._undo(mv, attacker)
                    if not opp_win:
                        self.dtss_tt[tt_key] = (True, depth, mv)
                        return True, mv
                    continue
                self._do(mv, attacker)
                flag, _ = self._dtss(depth - 1, 3 - attacker, attacker)
                self._undo(mv, attacker)
                if self._dtss_timed_out:
                    return False, None
                if flag:
                    self.dtss_tt[tt_key] = (True, depth, mv)
                    return True, mv

            if not self._dtss_timed_out:
                self.dtss_tt[tt_key] = (False, depth, None)
            return False, None

    # ==================== 原料检测与预防性防守 ====================
    def _opp_has_material(self, opp):
        """判断 t==0 时对手是否具备下回合直接发起双威胁的原料（修复 v9 遗漏活二的漏洞）：
        1) 对手 3 路 >= 1 条（1 条 3 路即可通过同路下两子成活五，或配合 2 路成双威胁）；
        2) 或对手 2 路 >= 3 条（活二 . . X X . . 有 5 条 2 路，一回合可成活四双威胁）。
        """
        bk = self.buckets
        if opp == BLACK:
            return len(bk[3][0]) >= 1 or len(bk[2][0]) >= 3
        return len(bk[0][3]) >= 1 or len(bk[0][2]) >= 3

    def _opp_key_points(self, opp):
        """对手 3 路与热点 2 路上的关键封锁点（覆盖路数加权降序）。"""
        bk = self.buckets
        r3, r2 = (bk[3][0], bk[2][0]) if opp == BLACK else (bk[0][3], bk[0][2])
        b = self.board
        rslots = self.road_slots
        cnt = {}
        for rid in r3:
            for s in rslots[rid]:
                if b[s] == EMPTY:
                    cnt[s] = cnt.get(s, 0) + 4
        for rid in r2:
            for s in rslots[rid]:
                if b[s] == EMPTY:
                    cnt[s] = cnt.get(s, 0) + 1
        pts = sorted(cnt, key=lambda p: -cnt[p])
        return pts[:10]

    def _opp_can_dtss(self, opp, depths, deadline):
        saved = self._dtss_deadline
        self._dtss_deadline = min(deadline, self._deadline)
        try:
            for d in depths:
                if time.perf_counter() >= self._dtss_deadline:
                    return False
                won, _, timed_out = self._run_dtss(d, opp, opp)
                if won:
                    return True
                if timed_out:
                    return False
            return False
        finally:
            self._dtss_deadline = saved

    def _preemptive_defense(self, color, opp):
        """预防性破坏：生成破坏对手 3 路/活 2 路原料的候选着法，并用反向 DTSS 验证安全性。"""
        keys = self._opp_key_points(opp)
        singles = self._rank_singles(color)
        dev = [idx for _, idx in singles[:8]]

        cands = []
        seen = set()
        # 1) 两子纯封锁
        kn = min(len(keys), 6)
        for i in range(kn):
            for j in range(i + 1, kn):
                a, c = keys[i], keys[j]
                mv = (a, c) if a < c else (c, a)
                if mv not in seen:
                    seen.add(mv)
                    cands.append(mv)
        # 2) 一子封锁 + 一子发展
        for k in keys[:5]:
            for d in dev[:5]:
                if k != d:
                    mv = (k, d) if k < d else (d, k)
                    if mv not in seen:
                        seen.add(mv)
                        cands.append(mv)
        # 3) 我方高分反击（若能直接造威胁打断对手节奏）
        atks = self._two_threats_attack_moves(color)
        for _, _, mv in atks[:4]:
            if mv not in seen:
                seen.add(mv)
                cands.append(mv)

        if not cands:
            return None

        cands.sort(key=lambda m: -self._pair_delta(m[0], m[1], color))
        safe = []
        check_deadline = min(self._t0 + 0.55 * self.time_limit, self._deadline - 0.5)
        for mv in cands[:16]:
            if len(safe) >= 5 and time.perf_counter() >= check_deadline:
                break
            self._do(mv, color)
            t_opp, opp_blocks = self._analyze_threats(opp)
            if t_opp >= 3:
                self._undo(mv, color)
                return [mv]
            if t_opp == 0:
                ok = not self._opp_can_dtss(opp, self.DTSS_WARN_DEPTHS, check_deadline)
            elif t_opp == 2:
                # 反击双威胁不能盲目判安全：必须确认对手所有合法双防里没有任何一招能反杀/反造双威胁
                ok = True
                for omv in opp_blocks:
                    self._do(omv, opp)
                    if self._has_win(color):
                        self._undo(omv, opp)
                        continue
                    t_me, _ = self._analyze_threats(color)
                    if t_me >= 2:
                        ok = False
                    self._undo(omv, opp)
                    if not ok:
                        break
            else:
                # t_opp == 1：对手只需 1 子解围，另 1 子仍可反攻，不能盲目判安全
                ok = False
            self._undo(mv, color)
            if ok:
                safe.append(mv)
                if len(safe) >= 6:
                    break

        pool = safe if safe else cands[:8]
        pool.sort(key=lambda m: -self._pair_delta(m[0], m[1], color))
        return pool

    # ==================== Alpha-Beta (Negamax + PVS + LMR + Quiescence) ====================
    def _check_time(self):
        self._nodes += 1
        if (self._nodes & 63) == 0 and time.perf_counter() >= self._deadline:
            raise _SearchTimeout()

    def _quiesce(self, alpha, beta, mover, ply, qdepth):
        """静态/威胁延伸搜索：消除深度截断时把可解双威胁误判为必败的水平线效应。"""
        self._check_time()
        if self._has_win(mover):
            return WIN_SCORE - ply

        t, blocks = self._analyze_threats(mover)
        if t >= 3:
            return -WIN_SCORE + ply

        if t == 2 and qdepth > 0:
            # 全部 <= 4 个强制双防走法延伸到底
            best = -INF
            defs = list(blocks)
            if len(defs) > 1:
                defs.sort(key=lambda m: -self._pair_delta(m[0], m[1], mover))
            for mv in defs:
                self._do(mv, mover)
                try:
                    v = -self._quiesce(-beta, -alpha, 3 - mover, ply + 1, qdepth - 1)
                finally:
                    self._undo(mv, mover)
                if v > best:
                    best = v
                if v > alpha:
                    alpha = v
                if alpha >= beta:
                    break
            return best

        return self._evaluate_quiet(mover, t_self=t)

    def _ab(self, depth, alpha, beta, mover, ply):
        self._check_time()

        # 立即终局判定（永远优先于 TT 静态值）
        if self._has_win(mover):
            return WIN_SCORE - ply

        # 置换表查询
        tt_key = (self.hash, mover)
        tt_move = None
        entry = self.tt.get(tt_key)
        if entry is not None:
            e_val, e_depth, e_flag, e_mv = entry
            tt_move = e_mv
            if e_depth >= depth:
                if e_flag == EXACT:
                    return e_val
                if e_flag == LOWER:
                    if e_val > alpha:
                        alpha = e_val
                else:
                    if e_val < beta:
                        beta = e_val
                if alpha >= beta:
                    return e_val

        if depth <= 0:
            return self._quiesce(alpha, beta, mover, ply, self.MAX_QDEPTH)

        moves, t = self._gen_moves(
            mover, ply=ply, tt_move=tt_move, include_synergy=(ply <= 1)
        )
        if t >= 3:
            return -WIN_SCORE + ply
        if not moves:
            return self._evaluate_quiet(mover, t_self=t)

        # t == 0 且己方有足够 3 路原料时，检测能否一手打穿（三威胁直接判胜）并将优质双威胁提前
        if t == 0:
            bk = self.buckets
            n3 = len(bk[3][0]) if mover == BLACK else len(bk[0][3])
            if n3 >= 2:
                atks = self._two_threats_attack_moves(mover)
                if atks:
                    if atks[0][0] == 0:
                        # 对方无即时威胁(t==0)且我方打出三威胁 -> 下回合必胜！
                        val = WIN_SCORE - ply - 1
                        self.tt[tt_key] = (val, depth, EXACT, atks[0][2])
                        return val
                    if depth >= 2:
                        seen_m = set(moves[:self.root_width])
                        ins = []
                        for _, _, amv in atks[:3]:
                            if amv not in seen_m:
                                ins.append(amv)
                        if ins:
                            moves = ins + moves

        # 威胁延伸：被迫双防且分支极窄（<= 4）时，延伸 1 层看清后果
        ext = 1 if (t == 2 and ply < self.max_depth + 4) else 0
        width = len(moves) if t == 2 else (self.root_width if depth >= 3 else self.node_width)

        orig_alpha = alpha
        best_v = -INF
        best_mv = moves[0]

        for idx, mv in enumerate(moves[:width]):
            self._do(mv, mover)
            try:
                next_depth = depth - 1 + ext
                if idx == 0:
                    v = -self._ab(next_depth, -beta, -alpha, 3 - mover, ply + 1)
                else:
                    # LMR：平静节点中排位靠后的着法减深试探
                    reduction = 1 if (t == 0 and depth >= 3 and idx >= 3 and ext == 0) else 0
                    v = -self._ab(next_depth - reduction, -alpha - 1, -alpha, 3 - mover, ply + 1)
                    if v > alpha and reduction > 0:
                        v = -self._ab(next_depth, -alpha - 1, -alpha, 3 - mover, ply + 1)
                    if alpha < v < beta:
                        v = -self._ab(next_depth, -beta, -alpha, 3 - mover, ply + 1)
            finally:
                self._undo(mv, mover)

            if v > best_v:
                best_v = v
                best_mv = mv
                if v > alpha:
                    alpha = v
                    if alpha >= beta:
                        # 记录 Killer 与 History
                        ks = self.killers.get(ply)
                        if ks is None:
                            self.killers[ply] = [mv]
                        elif mv not in ks:
                            ks.insert(0, mv)
                            if len(ks) > 2:
                                ks.pop()
                        self.history[mv] = self.history.get(mv, 0) + depth * depth
                        break

        # 仅在正常完成时写入 TT（若超时已抛异常，绝不污染 TT）
        if best_v <= orig_alpha:
            flag = UPPER
        elif best_v >= beta:
            flag = LOWER
        else:
            flag = EXACT
        self.tt[tt_key] = (best_v, depth, flag, best_mv)
        return best_v

    def _iterative_deepening(self, color, root_moves):
        """迭代加深 + 期望窗口 + PVS，保证任何时刻超时都返回完整上一层的最优解。"""
        best_mv = root_moves[0]
        prev_score = 0
        ordered = list(root_moves[:self.root_width])

        for depth in range(1, self.max_depth + 1):
            if depth > 1 and time.perf_counter() >= self._deadline:
                break

            # 期望窗口
            if depth >= 3 and abs(prev_score) < WIN_SCORE // 2:
                delta = 1500
                alpha, beta = prev_score - delta, prev_score + delta
            else:
                alpha, beta = -INF, INF

            try:
                while True:
                    cur_best_mv = ordered[0]
                    cur_best_v = -INF
                    a = alpha
                    for idx, mv in enumerate(ordered):
                        self._do(mv, color)
                        try:
                            if idx == 0:
                                v = -self._ab(depth - 1, -beta, -a, 3 - color, 1)
                            else:
                                v = -self._ab(depth - 1, -a - 1, -a, 3 - color, 1)
                                if a < v < beta:
                                    v = -self._ab(depth - 1, -beta, -a, 3 - color, 1)
                        finally:
                            self._undo(mv, color)

                        if v > cur_best_v:
                            cur_best_v = v
                            cur_best_mv = mv
                            if v > a:
                                a = v
                        if a >= beta:
                            break

                    # 期望窗口命中检查
                    if cur_best_v <= alpha and alpha > -INF:
                        alpha = max(-INF, alpha - 6000)
                        if alpha <= -100000:
                            alpha = -INF
                        continue
                    if cur_best_v >= beta and beta < INF:
                        if cur_best_mv in ordered:
                            ordered.remove(cur_best_mv)
                            ordered.insert(0, cur_best_mv)
                        beta = min(INF, beta + 6000)
                        if beta >= 100000:
                            beta = INF
                        continue

                    best_mv = cur_best_mv
                    prev_score = cur_best_v
                    # 把本层最优着法提前到下一层第一位（PV 优先）
                    if best_mv in ordered:
                        ordered.remove(best_mv)
                        ordered.insert(0, best_mv)
                    break

                # 已找到确定必胜线则提前结束
                if prev_score >= WIN_SCORE - 1000:
                    break
            except _SearchTimeout:
                break

        return best_mv

    # ==================== 对外接口 ====================
    def get_moves(self, game, color, n_stones):
        self._t0 = time.perf_counter()
        self._deadline = self._t0 + self.time_limit
        self._dtss_deadline = self._deadline
        self._nodes = 0

        self._sync(game)
        if n_stones <= 0:
            return []
        if self.total_stones == 0:
            m = self.N // 2
            return [(m, m)] if n_stones == 1 else [(m, m), (m, m + 1)]

        # 清理本回合搜索表
        self.tt.clear()
        self.dtss_tt.clear()
        self.killers.clear()
        self.history.clear()

        opp = 3 - color

        # ---- 1 子情形（黑首手或残局剩 1 子）----
        if n_stones == 1:
            bk = self.buckets
            fiveL = bk[5][0] if color == BLACK else bk[0][5]
            if fiveL:
                for s in self.road_slots[fiveL[-1]]:
                    if self.board[s] == EMPTY:
                        return [self.rc[s]]
            t, blocks = self._analyze_threats(color)
            if t == 1:
                best_b = max(blocks, key=lambda s: self._single_point_score(s, color))
                return [self.rc[best_b]]
            if t == 2:
                best_pair = max(blocks, key=lambda m: self._pair_delta(m[0], m[1], color))
                return [self.rc[best_pair[0]]]
            singles = self._rank_singles(color)
            if singles:
                return [self.rc[singles[0][1]]]
            return [self.rc[self._any_empty()]]

        # ---- 1. 己方一手成六 ----
        win_mv = self._can_win(color)
        if win_mv is not None:
            return [self.rc[win_mv[0]], self.rc[win_mv[1]]]

        # ---- 2. 威胁应对（t > 0）：精确防守 + 反向健全 DTSS 安全验证 + AB 择优 ----
        t, blocks = self._analyze_threats(color)
        if t > 0:
            if t == 2:
                defs = list(blocks)
            elif t == 1:
                defs, _ = self._gen_moves(color, ply=0, include_synergy=True)
            else:
                defs = self._many_threats_best_pairs(color, limit=6)

            if not defs:
                e1 = self._any_empty()
                return [self.rc[e1], self.rc[self._any_empty(skip=e1)]]

            defs.sort(key=lambda m: -self._pair_delta(m[0], m[1], color))
            # 唯一解直接返回
            if len(defs) == 1:
                return [self.rc[defs[0][0]], self.rc[defs[0][1]]]

            # 反向健全 DTSS 过滤掉会被对手连杀打穿的防守
            safe_defs = []
            def_deadline = min(self._t0 + 0.45 * self.time_limit, self._deadline - 0.5)
            for mv in defs[:12]:
                if safe_defs and time.perf_counter() >= def_deadline:
                    break
                self._do(mv, color)
                t_opp, _ = self._analyze_threats(opp)
                if t_opp >= 3:
                    # 边防边打出三威胁反杀！
                    self._undo(mv, color)
                    return [self.rc[mv[0]], self.rc[mv[1]]]
                broken = False
                if t_opp == 0:
                    broken = self._opp_can_dtss(opp, self.DTSS_DEF_DEPTHS, def_deadline)
                self._undo(mv, color)
                if not broken:
                    safe_defs.append(mv)

            pool = safe_defs if safe_defs else defs
            if len(pool) == 1:
                return [self.rc[pool[0][0]], self.rc[pool[0][1]]]
            # 剩余预算交给迭代加深 AB 精细比较安全防守
            best_mv = self._iterative_deepening(color, pool)
            return [self.rc[best_mv[0]], self.rc[best_mv[1]]]

        # ---- 3. t == 0：原料预警 + 双向健全 DTSS 杀线竞速 ----
        my_win_mv = None
        opp_has_win = False
        if self._opp_has_material(opp):
            warn_deadline = min(self._t0 + self.DTSS_WARN_BUDGET * self.time_limit,
                                self._deadline - 0.5)
            self._dtss_deadline = warn_deadline
            for d in self.DTSS_WARN_DEPTHS:
                if time.perf_counter() >= warn_deadline:
                    break
                # 先看自己同深度能否抢杀（先手占优）
                won_me, mv_me, to_me = self._run_dtss(d, color, color)
                if won_me and mv_me is not None:
                    return [self.rc[mv_me[0]], self.rc[mv_me[1]]]
                # 再看对手若拿到先手是否已有必胜杀线
                won_op, _, to_op = self._run_dtss(d, opp, opp)
                if won_op:
                    opp_has_win = True
                    break
                if to_me or to_op:
                    break
            self._dtss_deadline = self._deadline

            if opp_has_win:
                preempt_pool = self._preemptive_defense(color, opp)
                if preempt_pool:
                    if len(preempt_pool) == 1:
                        mv = preempt_pool[0]
                    else:
                        mv = self._iterative_deepening(color, preempt_pool)
                    return [self.rc[mv[0]], self.rc[mv[1]]]

        # ---- 4. 己方主动 DTSS 算杀（健全迭代加深）----
        atk_deadline = min(self._t0 + self.DTSS_ATTACK_BUDGET * self.time_limit,
                           self._deadline - 0.5)
        self._dtss_deadline = atk_deadline
        for d in self.DTSS_ATTACK_DEPTHS:
            if time.perf_counter() >= atk_deadline:
                break
            won, mv, timed_out = self._run_dtss(d, color, color)
            if won and mv is not None:
                return [self.rc[mv[0]], self.rc[mv[1]]]
            if timed_out:
                break
        self._dtss_deadline = self._deadline

        # ---- 5. 迭代加深 Alpha-Beta + PVS + LMR + Quiescence ----
        root_moves, _ = self._gen_moves(color, ply=0, include_synergy=True)
        # 补充优质双威胁着法进根候选，避免 AB 错过战术起手
        atks = self._two_threats_attack_moves(color)
        if atks:
            seen_r = set(root_moves)
            for reply_cnt, _, mv in atks[:6]:
                if reply_cnt == 0:
                    return [self.rc[mv[0]], self.rc[mv[1]]]
                if mv not in seen_r:
                    root_moves.insert(0, mv)
                    seen_r.add(mv)

        if not root_moves:
            e1 = self._any_empty()
            return [self.rc[e1], self.rc[self._any_empty(skip=e1)]]

        best_mv = self._iterative_deepening(color, root_moves)
        return [self.rc[best_mv[0]], self.rc[best_mv[1]]]

    def _any_empty(self, skip=-1):
        b = self.board
        for i in range(self.n2):
            if b[i] == EMPTY and i != skip:
                return i
        return 0
