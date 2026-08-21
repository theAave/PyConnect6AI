# -*- coding: utf-8 -*-
"""Alpha-Beta AI
"""

import random

from .base import Player
from ..game import EMPTY, BLACK, WHITE

INF = 10 ** 9
EXACT, LOWER, UPPER = 0, 1, 2
DIR4 = ((0, 1), (1, 0), (1, 1), (1, -1))
NEIGH = tuple((dx, dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1) if dx or dy)


class AlphaBetaAI(Player):
    name = "alphabeta"

    MY_VALUE = (1, 20, 40, 200, 200, 1_000_000)       # 窗口内己方 1..6 子
    OPP_VALUE = (1, 25, 50, 6000, 6000, 1_000_000)    # 窗口内对方 1..6 子
    DEF_W = 0.9                                       # 排序中对方增量权重

    def __init__(self, depth=3, width=10, seed=20260820):
        self.depth = depth
        self.width = width
        self._seed = seed
        rng = random.Random(seed)
        self.zobrist = [[rng.getrandbits(64) for _ in range(3)] for _ in range(361)]
        self.board = [EMPTY] * 361
        self.N = 19
        self.hash = 0
        self.me = EMPTY
        self.tt = {}

    # ---------------- 对外接口 ----------------
    def get_moves(self, game, color, n_stones):
        self.me = color
        self._sync(game)
        if n_stones <= 0:
            return []
        if not any(self.board):                       # 空盘：天元
            m = game.size // 2
            return [(m, m)] if n_stones == 1 else [(m, m), (m, m + 1)]

        self.tt = {}
        if n_stones == 1:                             # 仅黑方第一手
            singles = self._single_deltas(color, 3 - color)
            if singles:
                return [self._xy(singles[0][2])]
            return [self._xy(self._any_empty())]

        moves = self._ordered_moves(color)
        if not moves:                                 # 棋盘几乎满
            e1 = self._any_empty()
            return [self._xy(e1), self._xy(self._any_empty(skip=e1))]

        best, best_v, alpha = None, -INF, -INF
        for mv, exact in moves[:self.width]:
            if exact >= 900000:                       # 一手成六，直接返回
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
        if len(self.board) != n2:
            rng = random.Random(self._seed)
            self.zobrist = [[rng.getrandbits(64) for _ in range(3)] for _ in range(n2)]
            self.board = [EMPTY] * n2
        self.N = size
        b = self.board
        h = 0
        i = 0
        for row in game.grid:
            for v in row:
                b[i] = v
                if v != EMPTY:
                    h ^= self.zobrist[i][v]
                i += 1
        self.hash = h

    # ---------------- 道路估值 ----------------
    def _road_at(self, idx, color):
        """以 color 视角，计算经过 idx 的所有 6 格窗口道路价值和（Java InitRoads 单点）。"""
        b = self.board
        N = self.N
        r, c = divmod(idx, N)
        my, opp = self.MY_VALUE, self.OPP_VALUE
        total = 0
        for dx, dy in DIR4:
            for i in range(-5, 1):                    # 窗口起点 -5..0
                m = o = 0
                blocked = False
                for j in range(6):
                    rr = r + (i + j) * dx
                    cc = c + (i + j) * dy
                    if 0 <= rr < N and 0 <= cc < N:
                        v = b[rr * N + cc]
                        if v == color:
                            m += 1
                        elif v != EMPTY:
                            o += 1
                    else:
                        blocked = True
                if blocked:                           # 出界视为被挡
                    o += 1
                if m and not o:
                    total += my[m - 1]
                elif o and not m:
                    total -= opp[o - 1]
        return total

    def _evaluate(self, color):
        """整盘评估（Java evaluateBoard）：己方道路和 - 对方道路和。"""
        total = 0
        b = self.board
        for i in range(len(b)):
            v = b[i]
            if v == color:
                total += self._road_at(i, color)
            elif v != EMPTY:
                total -= self._road_at(i, v)
        return total

    # ---------------- 候选与走法 ----------------
    def _candidates(self):
        b = self.board
        N = self.N
        out = set()
        for i in range(N * N):
            if b[i] != EMPTY:
                r, c = divmod(i, N)
                for dx, dy in NEIGH:
                    for dist in (1, 2):
                        nr, nc = r + dx * dist, c + dy * dist
                        if 0 <= nr < N and 0 <= nc < N:
                            j = nr * N + nc
                            if b[j] == EMPTY:
                                out.add(j)
        return out

    def _single_deltas(self, color, opp):
        """每个候选点的（己方单点增量, 对方单点增量, idx），按综合分降序。"""
        res = []
        b = self.board
        for i in self._candidates():
            pre_o = self._road_at(i, color)
            b[i] = color
            post_o = self._road_at(i, color)
            b[i] = EMPTY
            pre_d = self._road_at(i, opp)
            b[i] = opp
            post_d = self._road_at(i, opp)
            b[i] = EMPTY
            res.append((post_o - pre_o, post_d - pre_d, i))
        res.sort(key=lambda t: -(t[0] + self.DEF_W * t[1]))
        return res

    def _pair_delta(self, a, b, color):
        """精确的两子组合增量（Java SimulateMove 的差值）。"""
        bd = self.board
        pre = self._road_at(a, color) + self._road_at(b, color)
        bd[a] = color
        bd[b] = color
        post = self._road_at(a, color) + self._road_at(b, color)
        bd[a] = EMPTY
        bd[b] = EMPTY
        return post - pre

    def _ordered_moves(self, color):
        """生成走法（两子组合）并排序。返回 [((i1, i2), 精确己方增量), ...]。
           完全还原 Java 的 GenerateLegalMoves + SimulateMove + sort 逻辑。
        """
        cand = list(self._candidates())
        if len(cand) < 2:
            return []

        res = []
        # 原版 Java 逻辑：对所有候选点两两组合，计算精确增量
        for i in range(len(cand)):
            a = cand[i]
            for j in range(i + 1, len(cand)):
                b = cand[j]
                delta = self._pair_delta(a, b, color)  # 精确计算组合增量
                res.append(((a, b), delta))

        # 按精确增量降序排序（对应 Java: Comparator.comparingInt(m -> -m.Value)）
        res.sort(key=lambda t: -t[1])
        return res

    # ---------------- Alpha-Beta ----------------
    def _ab(self, depth, alpha, beta, color):
        key = (self.hash, color)
        e = self.tt.get(key)
        if e is not None and e[1] >= depth:
            v, _, flag = e
            if flag == EXACT:
                return v
            if flag == LOWER:
                if v > alpha:
                    alpha = v
            elif v < beta:
                beta = v
            if alpha >= beta:
                return v

        if depth <= 0:
            return self._evaluate(self.me)

        moves = self._ordered_moves(color)
        if not moves:
            return self._evaluate(self.me)

        maximizing = (color == self.me)
        orig_alpha = alpha
        best_v = -INF if maximizing else INF
        for mv, exact in moves[:self.width]:
            if exact >= 800000:                       # 落子方一手成六
                return 5_000_000 if maximizing else -5_000_000
            self._do(mv, color)
            v = self._ab(depth - 1, alpha, beta, 3 - color)
            self._undo(mv, color)
            if maximizing:
                if v > best_v:
                    best_v = v
                if v > alpha:
                    alpha = v
            else:
                if v < best_v:
                    best_v = v
                if v < beta:
                    beta = v
            if beta <= alpha:
                break

        flag = EXACT
        if best_v <= orig_alpha:
            flag = UPPER
        elif best_v >= beta:
            flag = LOWER
        self.tt[key] = (best_v, depth, flag)
        return best_v

    # ---------------- 落子/撤子（含 Zobrist） ----------------
    def _do(self, mv, color):
        a, b = mv
        z = self.zobrist
        self.board[a] = color
        self.board[b] = color
        self.hash ^= z[a][color] ^ z[b][color]

    def _undo(self, mv, color):
        a, b = mv
        z = self.zobrist
        self.board[a] = EMPTY
        self.board[b] = EMPTY
        self.hash ^= z[a][color] ^ z[b][color]

    # ---------------- 工具 ----------------
    def _xy(self, idx):
        return divmod(idx, self.N)

    def _any_empty(self, skip=None):
        for i, v in enumerate(self.board):
            if v == EMPTY and i != skip:
                return i
        return 0
