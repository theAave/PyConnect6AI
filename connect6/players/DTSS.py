# -*- coding: utf-8 -*-
"""DTSS AI 。

核心思想：棋盘 = 全部 6 格"路"的集合，按 (黑子数, 白子数) 分桶。
落/撤一子只影响 ~24 条路，威胁检测与估值接近 O(1)。

"""

import time

from .base import Player
from ..game import EMPTY, BLACK, WHITE

SIDE = 19
N2 = SIDE * SIDE
DR = (1, 0, 1, -1)                      # 下、右、右下、右上
DC = (0, 1, 1, 1)
DIDX = (SIDE, 1, SIDE + 1, -SIDE + 1)   # 对应扁平索引步长

# 路估值表（Java mValueF / eValueF，原版先手/后手表相同）
M_VALUE = (0, 9, 520, 2070, 7890, 10020, 1000000)
E_VALUE = (0, 3, 480, 2670, 3887, 4900, 1000000)

BIG = 10 ** 9


class _Road:
    __slots__ = ("pos", "dir", "b", "w", "slot")

    def __init__(self, pos, d):
        self.pos = pos
        self.dir = d
        self.b = 0
        self.w = 0
        self.slot = -1


class _RoadTable:
    """全部合法 6 格路，按 (黑, 白) 分桶；add/remove 增量更新。"""

    def __init__(self):
        self.basic = [None] * (N2 * 4)          # pos*4+dir -> Road（仅合法路）
        self.wb = [[[] for _ in range(7)] for _ in range(7)]
        for pos in range(N2):
            r, c = divmod(pos, SIDE)
            for d in range(4):
                if 0 <= r + 5 * DR[d] < SIDE and 0 <= c + 5 * DC[d] < SIDE:
                    road = _Road(pos, d)
                    self.basic[pos * 4 + d] = road
                    self._push(road)

    def _push(self, road):
        b = self.wb[road.b][road.w]
        road.slot = len(b)
        b.append(road)

    def _pop(self, road):
        b = self.wb[road.b][road.w]
        i = road.slot
        last = b[-1]
        b[i] = last
        last.slot = i
        b.pop()

    def affected(self, pos):
        """包含 pos 的所有合法路。"""
        out = []
        basic = self.basic
        for d in range(4):
            step = DIDX[d]
            for i in range(6):
                idx = pos - step * i
                if 0 <= idx < N2:
                    rd = basic[idx * 4 + d]
                    if rd is not None:
                        out.append(rd)
        return out

    def add(self, pos, color):
        for road in self.affected(pos):
            self._pop(road)
            if color == BLACK:
                road.b += 1
            else:
                road.w += 1
            self._push(road)

    def remove(self, pos, color):
        for road in self.affected(pos):
            self._pop(road)
            if color == BLACK:
                road.b -= 1
            else:
                road.w -= 1
            self._push(road)

    def value(self, color):
        """从 color 视角的整盘估值（Java valueEstimate）。"""
        wb = self.wb
        v = 0
        if color == BLACK:
            for i in range(1, 7):
                v += len(wb[i][0]) * M_VALUE[i] - len(wb[0][i]) * E_VALUE[i]
        else:
            for i in range(1, 7):
                v += len(wb[0][i]) * M_VALUE[i] - len(wb[i][0]) * E_VALUE[i]
        return v

    def win_road(self, color):
        """color 的 5 路（补 1 子成六）或 4 路（补 2 子成六）。"""
        wb = self.wb
        if color == BLACK:
            if wb[5][0]:
                return wb[5][0][-1]
            if wb[4][0]:
                return wb[4][0][-1]
        else:
            if wb[0][5]:
                return wb[0][5][-1]
            if wb[0][4]:
                return wb[0][4][-1]
        return None


class _Board:
    __slots__ = ("grid", "nbr", "rt", "mover")

    def __init__(self):
        self.grid = [EMPTY] * N2
        self.nbr = [0] * N2          # 各点相邻棋子数（Java myBord）
        self.rt = _RoadTable()
        self.mover = BLACK

    def place(self, pos, color):
        self.grid[pos] = color
        r, c = divmod(pos, SIDE)
        nbr = self.nbr
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                if dr or dc:
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < SIDE and 0 <= nc < SIDE:
                        nbr[nr * SIDE + nc] += 1
        self.rt.add(pos, color)

    def unplace(self, pos, color):
        self.grid[pos] = EMPTY
        r, c = divmod(pos, SIDE)
        nbr = self.nbr
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                if dr or dc:
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < SIDE and 0 <= nc < SIDE:
                        nbr[nr * SIDE + nc] -= 1
        self.rt.remove(pos, color)

    def make_move(self, mv, color):
        self.place(mv[0], color)
        self.place(mv[1], color)
        self.mover = 3 - color

    def undo_move(self, mv, color):
        self.unplace(mv[0], color)
        self.unplace(mv[1], color)
        self.mover = color


class DTSSAI(Player):
    name = "DTSS"

    DTSS_DEPTHS = (3, 5, 7)      # 主攻 DTSS 深度序列
    ROOT_DTSS = 5                # 根节点走法验证深度

    def __init__(self, depth=3, time_limit=10.0, pool=16,
                 root_width=20, node_width=12):
        self.depth = int(depth)
        self.time_limit = float(time_limit)
        self.pool = int(pool)            # freeAttack 配对池大小
        self.root_width = int(root_width)
        self.node_width = int(node_width)

    # ==================== 对外接口 ====================
    def get_moves(self, game, color, n_stones):
        self._t0 = time.time()
        self._deadline = self._t0 + self.time_limit
        self.color = color
        self.record = []
        self.my_move = None
        # 同步内部棋盘（每次重建，避免增量维护出错）
        bd = _Board()
        i = 0
        for row in game.grid:
            for v in row:
                if v != EMPTY:
                    bd.place(i, v)
                i += 1
        bd.mover = color
        self.bd = bd
        if n_stones <= 0:
            return []
        if n_stones == 1:                # 黑方第一手：天元
            m = SIDE // 2
            return [(m, m)]
        mv = self._find_move()
        if mv is None:
            mv = self._any_pair()
        return [divmod(mv[0], SIDE), divmod(mv[1], SIDE)]

    def _time_ok(self, margin=0.0):
        return time.time() + margin < self._deadline

    # ==================== 主决策（Java findMove） ====================
    def _find_move(self):
        bd, color = self.bd, self.color
        # 1) 一手成六（5 路补 1 子 / 4 路补 2 子）
        mv = self._can_win(color)
        if mv is not None:
            return mv
        t = self._threats(color)
        # 2) 对方无威胁：DTSS 双威胁强攻
        if t == 0:
            for d in self.DTSS_DEPTHS:
                if time.time() > self._t0 + 0.4 * self.time_limit:
                    break
                self.record = []
                if self._dtss(d) and self.my_move is not None:
                    return self.my_move
        # 3) 双威胁：直接取最优防守
        t = self._threats(color)
        if t == 2:
            defs = self._two_threats_defense(color)
            if defs:
                defs.sort(key=lambda x: -x[0])
                return defs[0][1]
        # 4) 根节点 alpha-beta（每个候选走法再做 DTSS 必胜验证）
        moves = self._gen_moves(color, t)
        if not moves:
            fa = self._free_attack(color)
            if fa:
                fa.sort(key=lambda x: -x[0])
                return fa[0][1]
            return self._any_pair()
        moves.sort(key=lambda x: -x[0])
        best_mv, best_v = None, None
        for _, mv in moves[:self.root_width]:
            if best_v is not None and not self._time_ok(0.05):
                break
            bd.make_move(mv, color)
            v = -self._ab(-BIG, BIG, self.depth - 1, 3 - color)
            won = False
            if self._time_ok(0.3):
                self.record = [mv]
                if self._dtss(self.ROOT_DTSS):
                    won = True
            bd.undo_move(mv, color)
            if won:
                return mv
            if best_v is None or v > best_v:
                best_v, best_mv = v, mv
        if best_mv is not None:
            return best_mv
        # 5) 兜底
        fa = self._free_attack(color)
        if fa:
            fa.sort(key=lambda x: -x[0])
            return fa[0][1]
        return self._any_pair()

    # ==================== 一手成六（Java canWin） ====================
    def _can_win(self, color):
        road = self.bd.rt.win_road(color)
        if road is None:
            return None
        g = self.bd.grid
        start, d = road.pos, DIDX[road.dir]
        s1 = s2 = -1
        for i in range(6):
            t = start + i * d
            if g[t] == EMPTY:
                if s1 < 0:
                    s1 = t
                elif s2 < 0:
                    s2 = t
        if s1 < 0:
            return None
        if s2 < 0:
            for i in range(N2):
                if i != s1 and g[i] == EMPTY:
                    s2 = i
                    break
        return (s1, s2)

    # ==================== 威胁计算（Java calculateThreats） ====================
    def _threats(self, color):
        """对方（对 color 方）的四路/五路威胁需几子封堵：0/1/2/3+。"""
        rt = self.bd.rt
        g = self.bd.grid
        if color == BLACK:
            fourL, fiveL = rt.wb[0][4], rt.wb[0][5]
        else:
            fourL, fiveL = rt.wb[4][0], rt.wb[5][0]
        nf, nv = len(fourL), len(fiveL)
        if nf + nv == 0:
            return 0
        # 单点可全清 -> 1（能全清的点必在所有威胁路上，任取一条检测）
        rl = fourL if nf else fiveL
        road = rl[-1]
        start, d = road.pos, DIDX[road.dir]
        add, rem = rt.add, rt.remove
        for i in range(6):
            pos = start + i * d
            if g[pos] != EMPTY:
                continue
            add(pos, color)
            t = len(fourL) + len(fiveL)
            rem(pos, color)
            if t == 0:
                return 1
        # 收集全部封堵点
        poslist = []
        visit = bytearray(N2)
        for lst in (fiveL, fourL):
            for road in lst:
                start, d = road.pos, DIDX[road.dir]
                for j in range(6):
                    pos = start + j * d
                    if g[pos] != EMPTY:
                        continue
                    if not visit[pos]:
                        visit[pos] = 1
                        poslist.append(pos)
        if len(poslist) > 40:
            return 3
        # 两点可全清 -> 2
        n = len(poslist)
        for i in range(n):
            pi = poslist[i]
            for j in range(i + 1, n):
                pj = poslist[j]
                add(pi, color)
                add(pj, color)
                ok = (len(fourL) + len(fiveL) == 0)
                rem(pj, color)
                rem(pi, color)
                if ok:
                    return 2
        return 3

    # ==================== 走法生成（按威胁等级） ====================
    def _gen_moves(self, mover, t):
        if t == 0:
            return self._free_attack(mover)
        if t == 1:
            return self._one_threats_defense(mover)
        if t == 2:
            return self._two_threats_defense(mover)
        return self._many_threats_defense(mover)

    def _collect(self, lists):
        """各路上全部空点（去重）。"""
        g = self.bd.grid
        out = []
        visit = bytearray(N2)
        for lst in lists:
            for road in lst:
                start, d = road.pos, DIDX[road.dir]
                for i in range(6):
                    pos = start + i * d
                    if g[pos] != EMPTY:
                        continue
                    if not visit[pos]:
                        visit[pos] = 1
                        out.append(pos)
        return out

    def _free_attack(self, mover):
        """无威胁时：邻子空点按单子估值排序，前 pool 名两两配对打分。"""
        nodes = self._findblanks(mover)
        if len(nodes) < 2:
            return []
        nodes.sort(key=lambda t: -t[1])
        choose = min(self.pool, len(nodes) // 2)
        rt = self.bd.rt
        add, rem, val = rt.add, rt.remove, rt.value
        out = []
        for a in range(choose):
            pa = nodes[a][0]
            for b in range(a + 1, choose):
                pb = nodes[b][0]
                add(pa, mover)
                add(pb, mover)
                out.append((val(mover), (pa, pb)))
                rem(pb, mover)
                rem(pa, mover)
        return out

    def _findblanks(self, mover):
        """空且邻子数>0 的点，按单子放置后的估值打分（Java findblanks）。"""
        bd = self.bd
        rt, g, nbr = bd.rt, bd.grid, bd.nbr
        add, rem, val = rt.add, rt.remove, rt.value
        out = []
        for i in range(N2):
            if nbr[i] > 0 and g[i] == EMPTY:
                add(i, mover)
                out.append((i, val(mover)))
                rem(i, mover)
        return out

    def _one_threats_defense(self, mover):
        """单威胁：单点封堵 + 估值不低于均值的发展点。"""
        rt, g = self.bd.rt, self.bd.grid
        if mover == BLACK:
            fourL, fiveL = rt.wb[0][4], rt.wb[0][5]
        else:
            fourL, fiveL = rt.wb[4][0], rt.wb[5][0]
        add, rem, val = rt.add, rt.remove, rt.value
        # 找出可单点全清的封堵点
        blocks = []
        visit = bytearray(N2)
        for lst in (fourL, fiveL):
            for road in lst:
                start, d = road.pos, DIDX[road.dir]
                for i in range(6):
                    pos = start + i * d
                    if g[pos] != EMPTY or visit[pos]:
                        continue
                    visit[pos] = 1
                    add(pos, mover)
                    ok = (len(fourL) + len(fiveL) == 0)
                    rem(pos, mover)
                    if ok:
                        blocks.append(pos)
        if not blocks:
            return []
        nodes = self._findblanks(mover)
        if not nodes:
            nodes = [(p, 0) for p in blocks]
        nodes.sort(key=lambda t: -t[1])
        avg = sum(s for _, s in nodes) / len(nodes)
        picked = [nd for nd in nodes if nd[1] >= avg] or nodes
        out = []
        for b in blocks:
            for p, _ in picked[:20]:
                if p == b:
                    continue
                add(b, mover)
                add(p, mover)
                out.append((val(mover), (b, p)))
                rem(p, mover)
                rem(b, mover)
        return out

    def _two_threats_defense(self, mover):
        """双威胁：两子全清的所有组合，按估值打分。"""
        rt, g = self.bd.rt, self.bd.grid
        if mover == BLACK:
            fourL, fiveL = rt.wb[0][4], rt.wb[0][5]
        else:
            fourL, fiveL = rt.wb[4][0], rt.wb[5][0]
        cand = self._collect((fourL, fiveL))
        if len(cand) > 44:
            cand = cand[:44]
        add, rem, val = rt.add, rt.remove, rt.value
        out = []
        n = len(cand)
        for i in range(n):
            for j in range(i + 1, n):
                add(cand[i], mover)
                add(cand[j], mover)
                if len(fourL) + len(fiveL) == 0:
                    out.append((val(mover), (cand[i], cand[j])))
                rem(cand[j], mover)
                rem(cand[i], mover)
        return out

    def _many_threats_defense(self, mover):
        """多威胁（>=3）：两子最小化残余威胁数。"""
        rt, g = self.bd.rt, self.bd.grid
        if mover == BLACK:
            fourL, fiveL = rt.wb[0][4], rt.wb[0][5]
        else:
            fourL, fiveL = rt.wb[4][0], rt.wb[5][0]
        cand = self._collect((fourL, fiveL))
        if len(cand) > 30:
            cand = cand[:30]
        add, rem, val = rt.add, rt.remove, rt.value
        minT = len(fourL) + len(fiveL)
        out = []
        n = len(cand)
        for i in range(n):
            for j in range(i + 1, n):
                add(cand[i], mover)
                add(cand[j], mover)
                nowT = len(fourL) + len(fiveL)
                if nowT < minT:
                    minT = nowT
                    out = [(val(mover), (cand[i], cand[j]))]
                elif nowT == minT:
                    out.append((val(mover), (cand[i], cand[j])))
                rem(cand[j], mover)
                rem(cand[i], mover)
        return out

    def _two_threats_attack(self, mover):
        """在己方 2/3 路的空点上落两子，能形成双威胁(>=2)的组合。"""
        rt, g = self.bd.rt, self.bd.grid
        if mover == BLACK:
            lists = (rt.wb[2][0], rt.wb[3][0])
        else:
            lists = (rt.wb[0][2], rt.wb[0][3])
        cand = self._collect(lists)
        if len(cand) > 16:
            cand = cand[:16]
        add, rem = rt.add, rt.remove
        opp = 3 - mover
        out = []
        n = len(cand)
        for i in range(n):
            for j in range(i + 1, n):
                add(cand[i], mover)
                add(cand[j], mover)
                if self._threats(opp) >= 2:
                    out.append((cand[i], cand[j]))
                rem(cand[j], mover)
                rem(cand[i], mover)
        return out

    # ==================== DTSS 威胁空间搜索 ====================
    def _dtss(self, depth):
        if depth <= 0 or not self._time_ok():
            return False
        bd = self.bd
        color = self.color
        mover = bd.mover
        if color != mover:
            # ---- 对方回合（防守方） ----
            if bd.rt.win_road(mover) is not None:
                return False            # 对方一手成六，攻击失败
            t = self._threats(mover)    # 我方威胁数
            if t >= 3:                  # 堵不住 -> 我方必胜
                if self.record:
                    self.my_move = self.record[0]
                    return True
                return False
            if t <= 1:                  # 无实质威胁，对方自由
                return False
            for _, mv in self._two_threats_defense(mover):
                bd.make_move(mv, mover)
                self.record.append(mv)
                flag = self._dtss(depth - 1)
                self.record.pop()
                bd.undo_move(mv, mover)
                if not flag:
                    return False        # 存在有效防守
            return True                 # 所有防守都失败
        else:
            # ---- 我方回合（进攻方） ----
            if bd.rt.win_road(color) is not None:
                if self.record:
                    self.my_move = self.record[0]
                    return True
                return False
            if self._threats(color) > 0 and self._threats(3 - color) == 0:
                return False            # 被迫防守，此攻击线放弃
            for mv in self._two_threats_attack(color):
                bd.make_move(mv, color)
                self.record.append(mv)
                flag = self._dtss(depth - 1)
                self.record.pop()
                bd.undo_move(mv, color)
                if flag:
                    return True
            return False

    # ==================== Alpha-Beta（negamax） ====================
    def _ab(self, alpha, beta, depth, mover):
        rt = self.bd.rt
        if rt.wb[6][0] or rt.wb[0][6]:          # 已终局
            if (mover == BLACK and rt.wb[6][0]) or (mover == WHITE and rt.wb[0][6]):
                return BIG
            return -BIG
        if rt.win_road(mover) is not None:      # 当前方一手成六
            return BIG
        if depth <= 0:
            return rt.value(mover)
        t = self._threats(mover)
        moves = self._gen_moves(mover, t)
        if not moves:
            return rt.value(mover)
        moves.sort(key=lambda x: -x[0])
        bd = self.bd
        best = -BIG
        for _, mv in moves[:self.node_width]:
            bd.make_move(mv, mover)
            v = -self._ab(-beta, -alpha, depth - 1, 3 - mover)
            bd.undo_move(mv, mover)
            if v > best:
                best = v
                if v > alpha:
                    alpha = v
                if alpha >= beta:
                    break
            if not self._time_ok():
                break
        return best

    # ==================== 工具 ====================
    def _any_pair(self):
        g = self.bd.grid
        out = []
        for i in range(N2):
            if g[i] == EMPTY:
                out.append(i)
                if len(out) == 2:
                    return (out[0], out[1])
        return (out[0], out[0]) if out else (0, 0)
