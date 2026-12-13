# -*- coding: utf-8 -*-
"""Connect6 并行评测：多开局 × 黑白换边 × 多进程，输出得分率与 Elo 估计（95% 置信区间）。

与 benchmark.py 的开局生成一致（同 seed 同开局），但：
  - 多进程并行（--workers），可跑几十上百盘；
  - 输出 Elo 差及置信区间，判断改动是否显著；
  - 支持 --games-log 保存每盘结果（CSV）。

用法：
  python bench_parallel.py --p1 policyab:8:10:3 --p2 alphabetav10:8:10:3 --openings 40 --workers 8
"""

import argparse
import math
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

from benchmark import make_openings
from connect6.game import Game, BLACK, WHITE
from connect6.players import make_player

_CACHE = {}


def _get_player(spec):
    # 同一进程内复用棋手对象（避免反复加载网络权重）；各棋手 get_moves 每次都会全量同步局面
    p = _CACHE.get(spec)
    if p is None:
        p = make_player(spec)
        _CACHE[spec] = p
    return p


def _play(task):
    gi, spec_b, spec_w, opening, size, max_rounds, p1_is_black = task
    b, w = _get_player(spec_b), _get_player(spec_w)
    if b is w:
        w = make_player(spec_w)
    g = Game(size)
    for r, c in opening:
        g.apply(r, c)
    players = {BLACK: b, WHITE: w}
    tb = tw = 0.0
    rounds = 0
    while not g.over and rounds < max_rounds:
        side = g.player
        ts = time.perf_counter()
        mvs = players[side].get_moves(g, side, g.stones_left)
        dt = time.perf_counter() - ts
        if side == BLACK:
            tb += dt
        else:
            tw += dt
        for x, y in mvs:
            g.apply(x, y)
            if g.over:
                break
        rounds += 1
    return gi, p1_is_black, g.winner, rounds, tb, tw


def elo_from_score(s):
    s = min(max(s, 1e-6), 1 - 1e-6)
    return -400.0 * math.log10(1.0 / s - 1.0)


def main():
    ap = argparse.ArgumentParser(description="Connect6 并行换边评测")
    ap.add_argument("--p1", required=True)
    ap.add_argument("--p2", required=True)
    ap.add_argument("--openings", type=int, default=40)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--size", type=int, default=19)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--max-rounds", type=int, default=100)
    ap.add_argument("--games-log", default="")
    args = ap.parse_args()

    openings = make_openings(args.openings, args.size, args.seed)
    tasks = []
    for i, op in enumerate(openings):
        tasks.append((2 * i, args.p1, args.p2, op, args.size, args.max_rounds, True))
        tasks.append((2 * i + 1, args.p2, args.p1, op, args.size, args.max_rounds, False))

    w1 = w2 = dr = 0
    t1 = t2 = 0.0
    rows = []
    t0 = time.perf_counter()
    print(f"=== P1=[{args.p1}] vs P2=[{args.p2}] | {len(openings)} 开局 x 换边 = {len(tasks)} 盘 | "
          f"workers={args.workers} ===", flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(_play, t) for t in tasks]
        for k, f in enumerate(as_completed(futs), 1):
            gi, p1b, winner, rounds, tb, tw = f.result()
            if p1b:
                t1 += tb
                t2 += tw
            else:
                t1 += tw
                t2 += tb
            if winner is None:
                dr += 1
                res = "draw"
            elif (winner == BLACK) == p1b:
                w1 += 1
                res = "P1"
            else:
                w2 += 1
                res = "P2"
            rows.append((gi, "P1" if p1b else "P2", res, rounds))
            n = w1 + w2 + dr
            s = (w1 + 0.5 * dr) / n
            print(f"  [{k:3d}/{len(tasks)}] 开局{gi // 2 + 1:3d}{'A' if p1b else 'B'} P1执{'黑' if p1b else '白'} "
                  f"-> {res:4s} ({rounds:2d} 回合) | 累计 P1 {w1}-{w2}-{dr} 得分率 {s * 100:.1f}%", flush=True)

    n = w1 + w2 + dr
    s = (w1 + 0.5 * dr) / max(n, 1)
    # 每盘得分方差 -> 得分率标准误 -> Elo 置信区间
    var = (w1 * (1 - s) ** 2 + w2 * (0 - s) ** 2 + dr * (0.5 - s) ** 2) / max(n - 1, 1)
    se = math.sqrt(var / max(n, 1))
    lo, hi = elo_from_score(s - 1.96 * se), elo_from_score(s + 1.96 * se)
    print(f"=== 结果: P1 {w1} 胜 / P2 {w2} 胜 / {dr} 平 | P1 得分率 {s * 100:.1f}% | "
          f"Elo 差 {elo_from_score(s):+.0f} (95% CI {lo:+.0f} ~ {hi:+.0f}) | "
          f"平均每盘用时 P1={t1 / n:.1f}s P2={t2 / n:.1f}s | 总耗时 {(time.perf_counter() - t0) / 60:.1f} min ===",
          flush=True)
    if args.games_log:
        with open(args.games_log, "w", encoding="utf-8") as fh:
            fh.write("game,p1_color_tag,result,rounds\n")
            for r in sorted(rows):
                fh.write(",".join(map(str, r)) + "\n")


if __name__ == "__main__":
    main()
