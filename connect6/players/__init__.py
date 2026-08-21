# -*- coding: utf-8 -*-
"""棋手包：工厂 + 插件注册。

设计要点：
  1. make_player(spec) 是唯一对外入口：字符串 -> 棋手对象
  2. _REGISTRY 是 "名字 -> 构造器" 的注册表
  3. register() 装饰器供手动注册；import 时自动扫描 players/ 下的
     所有模块，把模块内定义的 Player 子类按类属性 name 自动注册
     -> 新增 AI 只需丢一个 .py 文件进 players/ 目录，无需改这里
"""

import importlib
import inspect
import os
import pkgutil

from .base import Player
from .human import HumanPlayer

# name(小写) -> 构造函数。构造函数接受位置参数（如 depth/width）
_REGISTRY = {}

# 规格字符串中允许的别名
_ALIASES = {
    "h": "human", "man": "human",
    "g": "greedy",
    "ai": "alphabeta", "ab": "alphabeta",
}


def register(alias=None, factory=None):
    """注册棋手。

    用法一（装饰器）：
        @register("mcts")
        class MCTSAI(Player): ...

    用法二（直接调用）：
        register("human", HumanPlayer)
    """
    if factory is not None:                      # 直接调用形式
        _REGISTRY[alias.lower()] = factory
        return factory

    def deco(obj):
        name = (alias or obj.name).lower()
        _REGISTRY[name] = obj
        return obj
    return deco


def _auto_discover():
    """扫描本包内所有模块，把 Player 子类按 name 属性自动注册。

    已注册的名字不会被覆盖（手动 register 优先）。
    """
    pkg_dir = os.path.dirname(__file__)
    for m in pkgutil.iter_modules([pkg_dir]):
        mod = importlib.import_module(f".{m.name}", __package__)
        for _, obj in inspect.getmembers(mod, inspect.isclass):
            if (issubclass(obj, Player) and obj is not Player
                    and obj.__module__ == mod.__name__
                    and getattr(obj, "name", None)
                    and obj.name.lower() not in _REGISTRY):
                _REGISTRY[obj.name.lower()] = obj


def available():
    """返回所有已注册棋手名（排序后）。"""
    return sorted(_REGISTRY)


def make_player(spec):
    """根据字符串规格构造棋手。

    格式：
        名字                       基本棋手
        名字:参数1                  带一个参数（通常是 int）
        名字:参数1:参数2            带两个参数（如 alphabeta:3:10 = 深度3宽度10）

    例：
        make_player("human")
        make_player("greedy")
        make_player("alphabeta")          # 默认参数
        make_player("alphabeta:3:10")     # 深度 3、宽度 10
    """
    if isinstance(spec, Player):          # 已是棋手实例，原样返回
        return spec

    parts = [p.strip() for p in str(spec).lower().split(":")]
    name = _ALIASES.get(parts[0], parts[0])
    if name not in _REGISTRY:
        raise ValueError(
            f"未知棋手: {spec!r}。可用棋手: {', '.join(available())}")

    args = []
    for p in parts[1:]:
        if not p:
            raise ValueError(f"棋手规格格式错误: {spec!r}")
        try:
            args.append(int(p))           # 数字参数转 int
        except ValueError:
            args.append(p)                # 其余当字符串传（可扩展）
    return _REGISTRY[name](*args)


# ---- 先注册内置棋手，再扫描发现新插件 ----
register("human", HumanPlayer)
_auto_discover()
