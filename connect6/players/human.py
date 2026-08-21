# -*- coding: utf-8 -*-
from .base import Player


class HumanPlayer(Player):
    """人类棋手：由 GUI 收集鼠标点击驱动，无 get_moves 实现。"""
    human = True
    name = "human"
