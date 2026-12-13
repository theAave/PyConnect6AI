# -*- coding: utf-8 -*-
"""策略网络（Policy Net）训练数据采集：alphabetav10 / nnue 教师对弈，记录 (局面, 教师两子着法)。

每局随机选择两侧教师（alphabetav10 或 nnue），随机平衡开局 + 轻微根部噪声增加局面多样性。
噪声只改变“实际落下的棋”，记录的标签始终是教师搜索给出的着法。

输出：按块保存到 --out-dir/part_XXX.npz，字段：
  boards  (M, N*N) int8   局面（0 空 / 1 黑 / 2 白）
  colors  (M,)     int8   行棋方
  a, b    (M,)     int16  教师着法两子（扁平索引 r*N+c）
  threat  (M,)     int8   行棋方被威胁数 t（0/1/2）
  step    (M,)     int16  局内回合序号
  gid     (M,)     int32  对局 ID（训练/验证按对局划分）
  result  (M,)     int8   行棋方最终结果（1 胜 / 0 和或未分 / -1 负）

用法：
  python gen_policy_data.py --games 1200 --workers 16 --time 1.2
"""

import argparse
import glob
import os
import random
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

from connect6.game import Game, EMPTY, BLACK, WHITE
from connect6.players.alphabetav10 import AlphaBetav10AI
from connect6.players.nnue_ab import NNUEAlphaBetaAI


def _random_opening(game, rng):
    """天元 + 0/2/4/6 颗随机近邻棋子（保证停在回合边界）。"""
    mid = game.size // 2
    game.apply(mid, mid)
    n_extra = rng.choice((0, 2, 2, 4, 4, 6))
    radius = rng.choice((2, 3, 3, 4))
    placed = tries = 0
    while placed < n_extra and tries < 500 and not game.over:
        tries += 1
        r = mid + rng.randint(-radius, radius)
        c = mid + rng.randint(-radius, radius)
        if game.in_bounds(r, c) and game.grid[r][c] == EMPTY:
            game.apply(r, c)
            placed += 1


def _make_teacher(kind, tpm, seed):
    if kind == "nnue":
        return NNUEAlphaBetaAI(time_limit=tpm, seed=seed)
    return AlphaBetav10AI(time_limit=tpm, seed=seed)


def play_one(task):
    gid, seed, tpm, size, max_rounds = task
    rng = random.Random(seed)
    kinds = (rng.choice(("v10", "nnue")), rng.choice(("v10", "nnue")))
    players = {BLACK: _make_teacher(kinds[0], tpm, seed),
               WHITE: _make_teacher(kinds[1], tpm, seed + 1)}
    probe = AlphaBetav10AI(time_limit=tpm)

    game = Game(size)
    if rng.random() >= 0.08:
        _random_opening(game, rng)

    recs = []
    for step in range(max_rounds):
        if game.over:
            break
        side, n_st = game.player, game.stones_left
        mvs = players[side].get_moves(game, side, n_st)

        if n_st == 2 and len(mvs) == 2:
            probe._sync(game)
            if not probe._has_win(side):
                t, _ = probe._analyze_threats(side)
                if t <= 2:
                    a = mvs[0][0] * size + mvs[0][1]
                    b = mvs[1][0] * size + mvs[1][1]
                    recs.append((np.array(probe.board, dtype=np.int8), side, a, b, t, step))
                    # 根部噪声：仅在平静局面，从启发式前 4 候选中挑一个非教师着法实际落子
                    noise = 0.30 if step < 8 else 0.08
                    if t == 0 and rng.random() < noise:
                        cands, _ = probe._gen_moves(side, ply=0, include_synergy=False)
                        teacher = (min(a, b), max(a, b))
                        alts = [m for m in cands[:4] if m != teacher]
                        if alts:
                            ch = rng.choice(alts)
                            mvs = [probe.rc[ch[0]], probe.rc[ch[1]]]

        for x, y in mvs:
            if game.in_bounds(x, y) and game.grid[x][y] == EMPTY and not game.over:
                game.apply(x, y)

    winner = game.winner
    if not recs:
        return gid, None, winner, kinds
    m = len(recs)
    out = {
        "boards": np.stack([r[0] for r in recs]),
        "colors": np.array([r[1] for r in recs], dtype=np.int8),
        "a": np.array([r[2] for r in recs], dtype=np.int16),
        "b": np.array([r[3] for r in recs], dtype=np.int16),
        "threat": np.array([r[4] for r in recs], dtype=np.int8),
        "step": np.array([r[5] for r in recs], dtype=np.int16),
        "gid": np.full(m, gid, dtype=np.int32),
        "result": np.array([0 if winner is None else (1 if winner == r[1] else -1) for r in recs],
                           dtype=np.int8),
    }
    return gid, out, winner, kinds


def _flush(buf, out_dir, part):
    if not buf:
        return part
    merged = {k: np.concatenate([d[k] for d in buf]) for k in buf[0]}
    path = os.path.join(out_dir, f"part_{part:03d}.npz")
    np.savez_compressed(path, **merged)
    return part + 1


def main():
    ap = argparse.ArgumentParser(description="Connect6 策略网络数据采集")
    ap.add_argument("--games", type=int, default=1200)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--time", type=float, default=1.2, help="教师每步思考时间（秒）")
    ap.add_argument("--size", type=int, default=19)
    ap.add_argument("--max-rounds", type=int, default=100)
    ap.add_argument("--chunk", type=int, default=40, help="每多少局保存一个分块")
    ap.add_argument("--seed", type=int, default=777)
    ap.add_argument("--out-dir", default=os.path.join("connect6", "models", "policy_data"))
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    existing = sorted(glob.glob(os.path.join(args.out_dir, "part_*.npz")))
    part = len(existing)
    gid_base = args.seed * 100000 + part * 1000  # 续采时 gid 不冲突

    tasks = [(gid_base + i, args.seed * 7919 + i * 104729, args.time, args.size, args.max_rounds)
             for i in range(args.games)]
    t0 = time.perf_counter()
    buf, n_pos, done = [], 0, 0
    res_cnt = {BLACK: 0, WHITE: 0, None: 0}
    print(f"[PolicyData] {args.games} 局, workers={args.workers}, {args.time:.2f}s/步 -> {args.out_dir}",
          flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(play_one, t) for t in tasks]
        for f in as_completed(futs):
            gid, out, winner, kinds = f.result()
            done += 1
            res_cnt[winner] += 1
            if out is not None:
                buf.append(out)
                n_pos += len(out["gid"])
            if len(buf) >= args.chunk:
                part = _flush(buf, args.out_dir, part)
                buf = []
            if done % 10 == 0 or done == args.games:
                el = time.perf_counter() - t0
                print(f"  {done:5d}/{args.games} 局 | 局面 {n_pos:7d} | 黑胜 {res_cnt[BLACK]} 白胜 {res_cnt[WHITE]} "
                      f"未分 {res_cnt[None]} | {el / 60:.1f} min", flush=True)
    part = _flush(buf, args.out_dir, part)
    print(f"[PolicyData] 完成：{n_pos} 局面，{part} 个分块，{(time.perf_counter() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
