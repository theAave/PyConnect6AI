# -*- coding: utf-8 -*-
"""Connect6 AI 公平评测脚本：随机平衡开局 + 黑白换边对局 + 胜率与耗时统计。

解决确定性 AI 互博只下同一盘棋、难以区分强弱的问题。
用法示例：
  python benchmark.py --p1 nnue:8:10:2 --p2 alphabetav10:8:10:2 --openings 6
  python benchmark.py --p1 alphabetav10:8:10:2 --p2 dtss:3:2 --openings 6
"""

import argparse
import random
import time

from connect6.game import Game, EMPTY, BLACK, WHITE
from connect6.players import make_player


def make_openings(n_openings, size=19, seed=2026):
    """生成 n_openings 组天元附近的多样化 2 回合开局（黑 1 子 + 白 2 子 + 黑 2 子）。"""
    rng = random.Random(seed)
    mid = size // 2
    openings = []
    # 固定第 1 个为标准空盘开局
    openings.append([])
    while len(openings) < n_openings:
        pts = [(mid, mid)]
        used = {(mid, mid)}
        while len(pts) < 5:
            r = mid + rng.randint(-2, 2)
            c = mid + rng.randint(-2, 2)
            if 0 <= r < size and 0 <= c < size and (r, c) not in used:
                used.add((r, c))
                pts.append((r, c))
        openings.append(pts)
    return openings


def play_game(spec_b, spec_w, opening, size=19, max_rounds=100):
    b, w = make_player(spec_b), make_player(spec_w)
    g = Game(size)
    for r, c in opening:
        g.apply(r, c)
    players = {BLACK: b, WHITE: w}
    tb = tw = 0.0
    rounds = 0
    while not g.over and rounds < max_rounds:
        side = g.player
        p = players[side]
        ts = time.perf_counter()
        mvs = p.get_moves(g, side, g.stones_left)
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
    return g.winner, rounds, tb, tw


def main():
    ap = argparse.ArgumentParser(description="Connect6 平衡开局换边评测")
    ap.add_argument("--p1", required=True, help="棋手 1 规格，例如 nnue:8:10:2")
    ap.add_argument("--p2", required=True, help="棋手 2 规格，例如 alphabetav10:8:10:2")
    ap.add_argument("--openings", type=int, default=5, help="开局数（每组黑白换边共 2*openings 盘）")
    ap.add_argument("--size", type=int, default=19, help="棋盘尺寸")
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    openings = make_openings(args.openings, args.size, args.seed)
    w1 = w2 = dr = 0
    t1_sum = t2_sum = 0.0

    print(f"=== 评测: P1=[{args.p1}] vs P2=[{args.p2}] ({len(openings)} 开局 × 换边 = {2 * len(openings)} 盘) ===")
    for idx, op in enumerate(openings, 1):
        # 盘 A: P1 执黑 vs P2 执白
        win, rds, tb, tw = play_game(args.p1, args.p2, op, args.size)
        t1_sum += tb
        t2_sum += tw
        if win == BLACK:
            w1 += 1
            tag = "P1(B) 胜"
        elif win == WHITE:
            w2 += 1
            tag = "P2(W) 胜"
        else:
            dr += 1
            tag = "平局"
        print(f"  开局 {idx:2d}A (P1黑 vs P2白): {tag:8s} | {rds:2d} 回合 | P1={tb:5.1f}s P2={tw:5.1f}s")

        # 盘 B: P2 执黑 vs P1 执白
        win, rds, tb, tw = play_game(args.p2, args.p1, op, args.size)
        t2_sum += tb
        t1_sum += tw
        if win == WHITE:
            w1 += 1
            tag = "P1(W) 胜"
        elif win == BLACK:
            w2 += 1
            tag = "P2(B) 胜"
        else:
            dr += 1
            tag = "平局"
        print(f"  开局 {idx:2d}B (P2黑 vs P1白): {tag:8s} | {rds:2d} 回合 | P1={tw:5.1f}s P2={tb:5.1f}s")

    total = w1 + w2 + dr
    score1 = (w1 + 0.5 * dr) / max(total, 1) * 100.0
    print(f"=== 总战绩: P1 {w1} 胜 / P2 {w2} 胜 / {dr} 平 (P1 得分率 {score1:.1f}%) | 总用时 P1={t1_sum:.1f}s P2={t2_sum:.1f}s ===")


if __name__ == "__main__":
    main()
