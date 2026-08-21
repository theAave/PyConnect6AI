# -*- coding: utf-8 -*-
"""贪心 AI：攻防综合评分 + 回合内两子协调（原单文件版的 AI）。"""

from .base import Player
from ..game import EMPTY, BLACK, WHITE, DIRS

WIN_SCORE = 10_000_000


def _line_stats(grid, size, x, y, dx, dy, p):
    cnt, open_ends = 1, 0
    for sign in (1, -1):
        nx, ny = x + dx * sign, y + dy * sign
        while 0 <= nx < size and 0 <= ny < size and grid[nx][ny] == p:
            cnt += 1
            nx += dx * sign
            ny += dy * sign
        if 0 <= nx < size and 0 <= ny < size and grid[nx][ny] == EMPTY:
            open_ends += 1
    return cnt, open_ends


def _score_line(cnt, open_ends):
    if cnt >= 6:
        return WIN_SCORE
    table = {5: (1_000_000, 200_000), 4: (100_000, 20_000), 3: (10_000, 2_000),
             2: (1_000, 200), 1: (100, 20)}
    a, b = table[cnt]
    if open_ends == 2:
        return a
    if open_ends == 1:
        return b
    return 0


def _move_score(grid, size, x, y, p):
    return sum(_score_line(*_line_stats(grid, size, x, y, dx, dy, p))
               for dx, dy in DIRS)


def _candidates(grid, size, radius=2):
    cands = set()
    for x in range(size):
        for y in range(size):
            if grid[x][y] != EMPTY:
                for dx in range(-radius, radius + 1):
                    for dy in range(-radius, radius + 1):
                        nx, ny = x + dx, y + dy
                        if 0 <= nx < size and 0 <= ny < size and grid[nx][ny] == EMPTY:
                            cands.add((nx, ny))
    return list(cands)


def _combined(grid, size, x, y, player):
    return (_move_score(grid, size, x, y, player)
            + 0.9 * _move_score(grid, size, x, y, 3 - player))


class GreedyAI(Player):
    name = "greedy"

    def get_moves(self, game, color, n_stones):
        # 在副本上运算，避免污染真实局面
        grid = [row[:] for row in game.grid]
        size = game.size
        if n_stones <= 0:
            return []
        cands = _candidates(grid, size)
        if not cands:
            mid = size // 2
            return [(mid, mid + i) for i in range(n_stones) if 0 <= mid + i < size]

        # 一手取胜
        for (x, y) in cands:
            if _move_score(grid, size, x, y, color) >= WIN_SCORE:
                moves = [(x, y)]
                if n_stones == 2:
                    grid[x][y] = color
                    rest = _candidates(grid, size)
                    if rest:
                        moves.append(max(rest,
                                         key=lambda c: _combined(grid, size, c[0], c[1], color)))
                    grid[x][y] = EMPTY
                return moves

        ranked = sorted(cands, key=lambda c: -_combined(grid, size, c[0], c[1], color))
        if n_stones == 1:
            return [ranked[0]]

        top = ranked[:20]
        best_total, best_moves = -1, [top[0]]
        for (x1, y1) in top:
            s1 = _combined(grid, size, x1, y1, color)
            grid[x1][y1] = color
            c2 = _candidates(grid, size)
            if c2:
                (x2, y2) = max(c2, key=lambda c: _combined(grid, size, c[0], c[1], color))
                total = s1 + _combined(grid, size, x2, y2, color)
                if total > best_total:
                    best_total, best_moves = total, [(x1, y1), (x2, y2)]
            grid[x1][y1] = EMPTY
        return best_moves
