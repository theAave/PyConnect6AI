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
from concurrent.futures import ProcessPoolExecutor, as_completed
import time

from connect6.game import Game, BLACK, WHITE
from connect6.players import make_player


def _play_pair_worker(task):
    spec_b, spec_w, size = task
    b, w = make_player(spec_b), make_player(spec_w)
    g = Game(size)
    players = {BLACK: b, WHITE: w}
    rounds = 0
    tb = tw = 0.0
    t0 = time.perf_counter()
    while not g.over:
        side = g.player
        p = players[side]
        ts = time.perf_counter()
        moves = p.get_moves(g, side, g.stones_left)
        dt = time.perf_counter() - ts
        if side == BLACK:
            tb += dt
        else:
            tw += dt
        for x, y in moves:
            g.apply(x, y)
            if g.over:
                break
        rounds += 1
    return spec_b, spec_w, g.winner, rounds, tb, tw, time.perf_counter() - t0


def run_round_robin(specs, size=19, workers=8):
    tasks = [(b, w, size) for b in specs for w in specs if b != w]
    total_games = len(tasks)
    print(f"=== 组内双循环比赛: {', '.join(specs)}（共 {total_games} 盘, workers={workers}）===", flush=True)

    wins = {s: 0 for s in specs}
    losses = {s: 0 for s in specs}
    draws = {s: 0 for s in specs}
    bw_wins = {s: [0, 0] for s in specs}   # [执黑胜, 执白胜]
    matrix = {b: {w: "-" for w in specs} for b in specs}
    t0 = time.perf_counter()
    done = 0

    with ProcessPoolExecutor(max_workers=min(workers, total_games)) as ex:
        futs = [ex.submit(_play_pair_worker, t) for t in tasks]
        for f in as_completed(futs):
            sb, sw, winner, rounds, tb, tw, elapsed = f.result()
            done += 1
            if winner == BLACK:
                wins[sb] += 1
                losses[sw] += 1
                bw_wins[sb][0] += 1
                matrix[sb][sw] = f"B({rounds})"
                res_str = f"黑[{sb}]胜"
            elif winner == WHITE:
                wins[sw] += 1
                losses[sb] += 1
                bw_wins[sw][1] += 1
                matrix[sb][sw] = f"W({rounds})"
                res_str = f"白[{sw}]胜"
            else:
                draws[sb] += 1
                draws[sw] += 1
                matrix[sb][sw] = f"D({rounds})"
                res_str = "平局"
            print(f"[{done:2d}/{total_games}] 黑[{sb:12s}]({tb:5.1f}s) vs 白[{sw:12s}]({tw:5.1f}s) -> "
                  f"{res_str:18s} | {rounds:2d}回合 ({elapsed:.1f}s)", flush=True)

    print(f"\n=== 积分榜（总耗时 {time.perf_counter() - t0:.1f}s）===")
    order = sorted(specs, key=lambda s: (-(wins[s] + 0.5 * draws[s]), -wins[s], s))
    print(f"{'排名':<4} {'棋手':<14} {'胜':>3} {'负':>3} {'平':>3} {'胜率':>7} {'执黑胜':>6} {'执白胜':>6}")
    for rank, s in enumerate(order, 1):
        played = wins[s] + losses[s] + draws[s]
        rate = (wins[s] + 0.5 * draws[s]) / max(played, 1) * 100.0
        print(f"{rank:<4} {s:<14} {wins[s]:>3} {losses[s]:>3} {draws[s]:>3} {rate:>6.1f}% {bw_wins[s][0]:>6} {bw_wins[s][1]:>6}")

    print("\n=== 对阵矩阵（行=黑方, 列=白方; B=黑胜, W=白胜, 括号内为回合数）===")
    header = f"{'黑 \\ 白':<14}" + "".join(f"{w:>13}" for w in order)
    print(header)
    for b in order:
        row = f"{b:<14}" + "".join(f"{matrix[b][w]:>13}" for w in order)
        print(row)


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
    # 组内双循环比赛
    ap.add_argument("--rounds", action="store_true", help="是否进行组内双循环比赛")
    ap.add_argument("--players", default="alphabeta,DTSS,alphabetav3,alphabetav10,nnue",
                    help="双循环参赛棋手列表（逗号分隔）")
    ap.add_argument("--workers", type=int, default=8, help="双循环并行进程数")
    args = ap.parse_args()

    if args.rounds:
        specs = [s.strip() for s in args.players.split(",") if s.strip()]
        run_round_robin(specs, size=args.size, workers=args.workers)
    else:
        black, white = make_player(args.black), make_player(args.white)
        game = Game(args.size)
        if args.headless:
            run_headless(game, black, white)
        else:
            from connect6.gui import run_gui
            run_gui(game, black, white, args.delay)


if __name__ == "__main__":
    main()
