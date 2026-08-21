# -*- coding: utf-8 -*-
"""棋手抽象基类：所有棋手（AI 或人类）实现统一接口。"""


class Player:
    human = False     # 人类棋手由 GUI 驱动，不实现 get_moves
    name = "player"

    def get_moves(self, game, color, n_stones):
        """给定当前局面，返回本回合落子列表 [(x, y), ...]，长度应为 n_stones。

        game 为 connect6.game.Game 实例。实现方只读局面，不要修改 game 状态。
        """
        raise NotImplementedError
