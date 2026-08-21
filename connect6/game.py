# -*- coding: utf-8 -*-
"""Connect6 游戏核心：规则、棋盘、胜负判定。与界面、棋手完全解耦。"""

EMPTY, BLACK, WHITE = 0, 1, 2
DIRS = ((1, 0), (0, 1), (1, 1), (1, -1))


class Game:
    """一局游戏的状态机。apply() 一次落一子，自动处理回合切换。

    规则：黑先手只下 1 子，之后双方每回合各下 2 子；连成 6 子获胜。
    """

    def __init__(self, size=19):
        self.size = size
        self.grid = [[EMPTY] * size for _ in range(size)]
        self.player = BLACK        # 当前执子方
        self.stones_left = 1       # 本回合还需落子数（黑先手为 1）
        self.over = False
        self.winner = None         # BLACK / WHITE / None（平局或未结束）
        self.win_cells = None      # 获胜连线坐标
        self.total = 0

    def in_bounds(self, x, y):
        return 0 <= x < self.size and 0 <= y < self.size

    def check_win_at(self, x, y):
        """检查 (x,y) 处棋子是否连成 >=6 子。返回连线坐标列表或 None。"""
        p = self.grid[x][y]
        if p == EMPTY:
            return None
        for dx, dy in DIRS:
            cells = [(x, y)]
            for sign in (1, -1):
                nx, ny = x + dx * sign, y + dy * sign
                while self.in_bounds(nx, ny) and self.grid[nx][ny] == p:
                    cells.append((nx, ny))
                    nx += dx * sign
                    ny += dy * sign
            if len(cells) >= 6:
                return cells
        return None

    def apply(self, x, y):
        """落一子。返回获胜连线（列表）或 None；非法落子抛异常。"""
        if self.over:
            raise RuntimeError("游戏已结束")
        if not self.in_bounds(x, y) or self.grid[x][y] != EMPTY:
            raise ValueError(f"非法落子 ({x},{y})")
        self.grid[x][y] = self.player
        self.total += 1
        win = self.check_win_at(x, y)
        if win:
            self.over = True
            self.winner = self.player
            self.win_cells = win
            return win
        if self.total == self.size * self.size:
            self.over = True
            self.winner = None
            return None
        self.stones_left -= 1
        if self.stones_left == 0:
            self.player = 3 - self.player
            self.stones_left = 2
        return None
