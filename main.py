# -*- coding: utf-8 -*-
"""Connect6 六子棋 —— 入口（棋手可插拔）。

用法示例：
  python main.py                                    # 人执黑 vs AlphaBeta AI
  python main.py --black human --white human        # 双人对战
  python main.py --black greedy --white alphabeta   # AI 对 AI（观战）
  python main.py --black alphabeta:3:10 --white greedy
  python main.py --black greedy --white alphabeta --headless   # 无界面对战

棋手格式：
  human                     人类（鼠标点击落子）
  greedy                    贪心 AI
  alphabeta[:深度[:宽度]]    Alpha-Beta AI（Java 版移植），默认深度 2、宽度 8
"""

import argparse
import time

from connect6.game import Game, BLACK, WHITE
from connect6.players import make_player


def run_headless(game, black, white):
    players = {BLACK: black, WHITE: white}
    rounds, t0 = 0, time.time()
    while not game.over:
        p, side = players[game.player], game.player
        t = time.time()
        moves = p.get_moves(game, side, game.stones_left)
        for x, y in moves:
            game.apply(x, y)
            if game.over:
                break
        rounds += 1
        print(f"回合{rounds:3d} {'黑' if side == BLACK else '白'}[{p.name}] "
              f"{moves}  ({time.time() - t:.2f}s)")
    if game.winner is None:
        print(f"结果: 平局，共 {rounds} 回合，总耗时 {time.time() - t0:.0f}s")
    else:
        w = players[game.winner]
        print(f"结果: {w.name}（{'黑' if game.winner == BLACK else '白'}）获胜，"
              f"共 {rounds} 回合，总耗时 {time.time() - t0:.0f}s")


def main():
    ap = argparse.ArgumentParser(
        description="Connect6 六子棋（棋手可插拔）",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="棋手: human | greedy | alphabeta[:depth[:width]]")
    ap.add_argument("--black", default="human", help="黑方棋手（默认 human）")
    ap.add_argument("--white", default="alphabeta", help="白方棋手（默认 alphabeta）")
    ap.add_argument("--size", type=int, default=19, help="棋盘大小（默认 19）")
    ap.add_argument("--delay", type=int, default=400, help="AI 落子动画间隔毫秒")
    ap.add_argument("--headless", action="store_true", help="无界面模式（AI 对战测试）")
    args = ap.parse_args()

    black, white = make_player(args.black), make_player(args.white)
    game = Game(args.size)
    if args.headless:
        run_headless(game, black, white)
    else:
        from connect6.gui import run_gui
        run_gui(game, black, white, args.delay)


if __name__ == "__main__":
    main()
