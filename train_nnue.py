# -*- coding: utf-8 -*-
"""Connect6 NNUE 数据采集与 PyTorch GPU 训练脚本。

流程：
1. 多进程自对弈 / 混合引擎对局（支持随机平衡开局 + 轻微根部探索噪声），采集局面特征：
   - 378 维规范 6 格路模式计数 pat_cnt
   - 18 维全局战术上下文 global_ctx
   - 当前行棋方 mover、浅层搜索估值 teacher_eval、终局胜负 outcome
2. 按对局 ID 划分训练/验证集（避免同局相邻局面泄露），在 GPU（CUDA）上用 PyTorch 训练双视角 NNUE：
   - Loss = BCEWithLogitsLoss(logit, (1 - w) * outcome + w * sigmoid(eval / scale))
3. 导出轻量 .npz 权重（connect6/models/nnue_v1.npz），并自动校验 PyTorch 与 NumPy 推理数值一致。

用法示例：
  python train_nnue.py --games 300 --epochs 40
  python train_nnue.py --games 200 --append --selfplay-model connect6/models/nnue_v1.npz --out connect6/models/nnue_v1.npz
  python train_nnue.py --skip-gen --data connect6/models/nnue_dataset.npz --epochs 60
"""

import argparse
import math
import os
import random
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

from connect6.game import Game, EMPTY, BLACK, WHITE
from connect6.nnue_features import (
    N_PATTERNS,
    GLOBAL_DIM,
    SWAP_CANON,
    PAT_SCALE,
    NNUE_SCORE_SCALE,
)
from connect6.players.alphabetav10 import AlphaBetav10AI, WIN_SCORE
from connect6.players.nnue_ab import NNUEAlphaBetaAI, _NNUEEvaluator, DEFAULT_MODEL_PATH
from connect6.players.DTSS import DTSSAI
from connect6.players.alphabetav3 import AlphaBetav3AI


# ==================== 数据采集（多进程 Worker） ====================
def _random_opening(game, rng, plies=3):
    """在天元附近生成多样化平衡开局，避免确定性 AI 重复下同一盘棋。"""
    mid = game.size // 2
    game.apply(mid, mid)  # 黑第一手天元
    for _ in range(plies):
        if game.over:
            break
        # 在已落子周围半径 2~3 的中心区域采样 2 子
        placed = 0
        tries = 0
        while placed < game.stones_left and tries < 200:
            tries += 1
            r = mid + rng.randint(-3, 3)
            c = mid + rng.randint(-3, 3)
            if game.in_bounds(r, c) and game.grid[r][c] == EMPTY:
                game.apply(r, c)
                placed += 1
                if game.over:
                    break


def _pick_noisy_move(engine, game, color, n_stones, rng, noise_prob=0.22):
    """带轻微根部探索的对弈走法，并返回 (moves, teacher_eval_or_None)。"""
    if n_stones != 2:
        return engine.get_moves(game, color, n_stones), None

    # 常规强搜索（获取战术与策略走法）
    mvs = engine.get_moves(game, color, n_stones)

    # 先同步检查当前局面的快速评估（作为教师平滑标签）
    engine._sync(game)
    if engine._has_win(color):
        return mvs, float(WIN_SCORE)
    t, _ = engine._analyze_threats(color)
    if t >= 3:
        return mvs, float(-WIN_SCORE)

    # 计算当前局面的快速 2-ply 教师搜索分
    engine._t0 = time.perf_counter()
    engine._deadline = engine._t0 + 0.08
    engine._nodes = 0
    engine.tt.clear()
    try:
        teacher_v = engine._ab(2, -10 ** 9, 10 ** 9, color, 0)
    except Exception:
        teacher_v = engine._evaluate_quiet(color, t_self=t)

    # 在无即时威胁的非强制局面下，以一定概率从 top-3 候选里抽样增加局面多样性
    if t == 0 and abs(teacher_v) < WIN_SCORE // 2 and rng.random() < noise_prob:
        cands, _ = engine._gen_moves(color, ply=0, include_synergy=False)
        if len(cands) >= 3:
            chosen = rng.choice(cands[:3])
            mvs = [engine.rc[chosen[0]], engine.rc[chosen[1]]]

    return mvs, float(teacher_v)


def _play_single_game(args):
    """子进程：跑一局对弈并采集全部有效非终局局面特征。"""
    game_id, seed, board_size, mode, selfplay_model, time_per_move = args
    rng = random.Random(seed)

    # 特征提取器（带增量路模式表）
    extractor = NNUEAlphaBetaAI(depth=2, width=8, time_limit=time_per_move, model_path="")

    if mode == "nnue_self" and selfplay_model and os.path.isfile(selfplay_model):
        p_black = NNUEAlphaBetaAI(depth=3, width=8, time_limit=time_per_move,
                                  model_path=selfplay_model, seed=seed)
        p_white = NNUEAlphaBetaAI(depth=3, width=8, time_limit=time_per_move,
                                  model_path=selfplay_model, seed=seed + 1)
    elif mode == "nnue_vs_v10" and selfplay_model and os.path.isfile(selfplay_model):
        p_black = NNUEAlphaBetaAI(depth=3, width=8, time_limit=time_per_move,
                                  model_path=selfplay_model, seed=seed)
        p_white = AlphaBetav10AI(depth=3, width=8, time_limit=time_per_move, seed=seed + 1)
        if game_id % 2 == 1:
            p_black, p_white = p_white, p_black
    elif mode == "nnue_vs_dtss" and selfplay_model and os.path.isfile(selfplay_model):
        p_black = NNUEAlphaBetaAI(depth=3, width=8, time_limit=time_per_move,
                                  model_path=selfplay_model, seed=seed)
        p_white = DTSSAI(depth=3, time_limit=max(0.20, time_per_move), pool=14, root_width=14, node_width=10)
        if game_id % 2 == 1:
            p_black, p_white = p_white, p_black
    elif mode == "vs_dtss":
        p_black = AlphaBetav10AI(depth=3, width=8, time_limit=time_per_move, seed=seed)
        p_white = DTSSAI(depth=3, time_limit=max(0.20, time_per_move), pool=14, root_width=14, node_width=10)
        if game_id % 2 == 1:
            p_black, p_white = p_white, p_black
    elif mode == "vs_v3":
        p_black = AlphaBetav10AI(depth=3, width=8, time_limit=time_per_move, seed=seed)
        p_white = AlphaBetav3AI(depth=3, width=8, top_single=12, seed=seed + 1)
        if game_id % 2 == 1:
            p_black, p_white = p_white, p_black
    else:
        p_black = AlphaBetav10AI(depth=3, width=8, time_limit=time_per_move, seed=seed)
        p_white = AlphaBetav10AI(depth=3, width=8, time_limit=time_per_move, seed=seed + 1)

    # 教师估值器：若有自对弈模型则使用 50/50 混合的 NNUE+v10 教师（避免纯抄手工权重）
    if selfplay_model and os.path.isfile(selfplay_model):
        teacher = NNUEAlphaBetaAI(depth=2, width=8, time_limit=0.06,
                                  model_path=selfplay_model, nnue_blend=0.5, seed=seed + 7)
    else:
        teacher = AlphaBetav10AI(depth=2, width=8, time_limit=0.06, seed=seed + 7)

    game = Game(board_size)
    # 10% 保留标准空盘（覆盖主流开局定式），其余 90% 随机平衡开局增加局面多样性
    if rng.random() >= 0.10:
        _random_opening(game, rng, plies=rng.choice((2, 3, 4)))

    players = {BLACK: p_black, WHITE: p_white}
    records = []
    max_rounds = 130

    for step in range(max_rounds):
        if game.over:
            break
        side = game.player
        n_st = game.stones_left
        p = players[side]

        # 采样当前局面特征（跳过必死/一手胜的平凡终局态，集中学习中局与战术判断）
        extractor._sync(game)
        if not extractor._has_win(side):
            t_self, _ = extractor._analyze_threats(side)
            if t_self <= 2:
                pat_cnt, ctx = extractor.extract_features(side, t_self=t_self)
                # 教师 2-ply 快速评估
                teacher._sync(game)
                teacher._t0 = time.perf_counter()
                teacher._deadline = teacher._t0 + 0.05
                teacher._nodes = 0
                teacher.tt.clear()
                try:
                    t_eval = float(teacher._ab(2, -10 ** 9, 10 ** 9, side, 0))
                except Exception:
                    t_eval = float(teacher._evaluate_quiet(side, t_self=t_self))
                records.append((pat_cnt, ctx, side, t_eval))

        # 走棋（对 v10/nnue 前 12 手加轻微探索噪声）
        noise = 0.25 if step < 10 else 0.08
        if isinstance(p, AlphaBetav10AI):
            mvs, _ = _pick_noisy_move(p, game, side, n_st, rng, noise_prob=noise)
        else:
            mvs = p.get_moves(game, side, n_st)

        for x, y in mvs:
            if game.in_bounds(x, y) and game.grid[x][y] == EMPTY:
                game.apply(x, y)
                if game.over:
                    break

    winner = game.winner
    if not records:
        return None

    # 若未决出胜负，按终局静态分软标记
    pats = np.array([r[0] for r in records], dtype=np.uint16)
    ctxs = np.array([r[1] for r in records], dtype=np.float32)
    movers = np.array([r[2] for r in records], dtype=np.int8)
    evals = np.array([r[3] for r in records], dtype=np.float32)
    outcomes = np.empty(len(records), dtype=np.float32)
    for i, mv_side in enumerate(movers):
        if winner is None:
            outcomes[i] = 0.5
        elif winner == mv_side:
            outcomes[i] = 1.0
        else:
            outcomes[i] = 0.0
    gids = np.full(len(records), game_id, dtype=np.int32)
    return pats, ctxs, movers, evals, outcomes, gids, winner


def generate_dataset(n_games, board_size, out_data_path, workers,
                     selfplay_model=None, time_per_move=0.14, seed=20261212, append=False):
    t0 = time.perf_counter()
    tasks = []
    has_sp = bool(selfplay_model and os.path.isfile(selfplay_model))
    for i in range(n_games):
        if has_sp:
            r = i % 10
            if r < 4:
                mode = "nnue_self"        # 40% NNUE 纯自对弈
            elif r < 7:
                mode = "nnue_vs_v10"      # 30% NNUE vs alphabetav10
            elif r < 9 and board_size == 19:
                mode = "nnue_vs_dtss"     # 20% NNUE vs DTSS（定向补盲）
            else:
                mode = "vs_dtss" if board_size == 19 else "v10_self"
        else:
            if i % 4 == 1 and board_size == 19:
                mode = "vs_dtss"
            elif i % 4 == 2:
                mode = "vs_v3"
            else:
                mode = "v10_self"
        tasks.append((i, seed + i * 97, board_size, mode, selfplay_model, time_per_move))

    all_pats, all_ctxs, all_movers, all_evals, all_outcomes, all_gids = [], [], [], [], [], []
    b_wins = w_wins = draws = 0
    done = 0

    print(f"[DataGen] 开始采集 {n_games} 局 ({board_size}x{board_size}, workers={workers}, {time_per_move:.2f}s/步)...")
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_play_single_game, t) for t in tasks]
        for f in as_completed(futs):
            res = f.result()
            done += 1
            if res is not None:
                pats, ctxs, movers, evals, outcomes, gids, winner = res
                all_pats.append(pats)
                all_ctxs.append(ctxs)
                all_movers.append(movers)
                all_evals.append(evals)
                all_outcomes.append(outcomes)
                all_gids.append(gids)
                if winner == BLACK:
                    b_wins += 1
                elif winner == WHITE:
                    w_wins += 1
                else:
                    draws += 1
            if done % max(1, n_games // 10) == 0 or done == n_games:
                n_pos = sum(len(x) for x in all_gids)
                print(f"  进度 {done:4d}/{n_games} | 局面数 {n_pos:6d} | 黑胜 {b_wins} 白胜 {w_wins} 和 {draws} | 耗时 {time.perf_counter() - t0:.1f}s")

    pats = np.concatenate(all_pats, axis=0)
    ctxs = np.concatenate(all_ctxs, axis=0)
    movers = np.concatenate(all_movers, axis=0)
    evals = np.concatenate(all_evals, axis=0)
    outcomes = np.concatenate(all_outcomes, axis=0)
    gids = np.concatenate(all_gids, axis=0)

    if append and os.path.isfile(out_data_path):
        old = np.load(out_data_path)
        gid_offset = int(old["gids"].max()) + 1 if len(old["gids"]) > 0 else 0
        pats = np.concatenate([old["pats"], pats], axis=0)
        ctxs = np.concatenate([old["ctxs"], ctxs], axis=0)
        movers = np.concatenate([old["movers"], movers], axis=0)
        evals = np.concatenate([old["evals"], evals], axis=0)
        outcomes = np.concatenate([old["outcomes"], outcomes], axis=0)
        gids = np.concatenate([old["gids"], gids + gid_offset], axis=0)

    os.makedirs(os.path.dirname(os.path.abspath(out_data_path)), exist_ok=True)
    np.savez_compressed(
        out_data_path,
        pats=pats, ctxs=ctxs, movers=movers, evals=evals, outcomes=outcomes, gids=gids,
    )
    print(f"[DataGen] 已保存 {len(gids)} 条局面至 {out_data_path}（总耗时 {time.perf_counter() - t0:.1f}s）")
    return out_data_path


# ==================== PyTorch NNUE 模型与 GPU 训练 ====================
def train_model(data_path, out_model_path, epochs=50, batch_size=512,
                lr=1.5e-3, hidden_ft=64, hidden1=48, hidden2=24,
                dropout=0.20, weight_decay=5e-3,
                eval_weight=0.15, eval_scale=0.0, seed=42):
    import torch
    import torch.nn as nn
    from torch.utils.data import TensorDataset, DataLoader

    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Train] PyTorch {torch.__version__} | 设备: {device}"
          + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))

    data = np.load(data_path)
    pats = data["pats"].astype(np.float32)       # (N, 378)
    ctxs = data["ctxs"].astype(np.float32)       # (N, 18)
    movers = data["movers"].astype(np.int64)     # (N,) 1=BLACK, 2=WHITE
    evals = data["evals"].astype(np.float32)     # (N,)
    outcomes = data["outcomes"].astype(np.float32)
    gids = data["gids"].astype(np.int64)

    # 仅保留决出胜负的对局局面，剔除超时截断的长盘“伪和局”噪声
    dec_mask = (outcomes != 0.5)
    pats = pats[dec_mask]
    ctxs = ctxs[dec_mask]
    movers = movers[dec_mask]
    evals = evals[dec_mask]
    outcomes = outcomes[dec_mask]
    gids = gids[dec_mask]

    # 将 pat_cnt 转为 (mover 视角, opp 视角)，并清零模式 0（全空路）
    pats[:, 0] = 0.0
    swap_idx = np.asarray(SWAP_CANON, dtype=np.int64)
    pats_swapped = pats[:, swap_idx]
    is_black = (movers == BLACK)[:, None]
    pat_me = np.where(is_black, pats, pats_swapped) * np.float32(PAT_SCALE)
    pat_op = np.where(is_black, pats_swapped, pats) * np.float32(PAT_SCALE)

    # 按对局 ID 切分 88% 训练 / 12% 验证（防止同局泄露）
    uniq_gids = np.unique(gids)
    rng = np.random.default_rng(seed)
    rng.shuffle(uniq_gids)
    n_val_games = max(1, int(len(uniq_gids) * 0.12))
    val_gid_set = set(uniq_gids[:n_val_games].tolist())
    val_mask = np.array([g in val_gid_set for g in gids], dtype=bool)
    tr_mask = ~val_mask

    # 自动 Texel 校准教师分数的平移偏置与缩放尺度 K（消除偶深度偏置与过饱和）
    mid_tr = tr_mask & (np.abs(evals) < WIN_SCORE * 0.5)
    ev_bias = float(np.median(evals[mid_tr])) if mid_tr.any() else 0.0
    if eval_scale <= 0.0 and mid_tr.any():
        ev_c = evals[mid_tr] - ev_bias
        y_c = outcomes[mid_tr]
        best_k, best_bce = 20000.0, 1e9
        for k in np.geomspace(2000.0, 80000.0, 60):
            p = 1.0 / (1.0 + np.exp(-np.clip(ev_c / k, -20.0, 20.0)))
            bce = float(-np.mean(y_c * np.log(p + 1e-7) + (1.0 - y_c) * np.log(1.0 - p + 1e-7)))
            if bce < best_bce:
                best_bce, best_k = bce, float(k)
        eval_scale = best_k
    elif eval_scale <= 0.0:
        eval_scale = 20000.0

    # 混合监督目标：以真实胜负为主（1 - eval_weight），辅以 Texel 校准后的平滑教师概率 + 轻微标签平滑
    clamped_eval = np.clip(evals - ev_bias, -80000.0, 80000.0)
    eval_prob = 1.0 / (1.0 + np.exp(-clamped_eval / np.float32(eval_scale)))
    hard_win = evals >= (WIN_SCORE * 0.5)
    hard_loss = evals <= -(WIN_SCORE * 0.5)
    smooth_out = outcomes * 0.96 + 0.02
    targets = (1.0 - eval_weight) * smooth_out + eval_weight * eval_prob
    targets = np.where(hard_win, 0.98, np.where(hard_loss, 0.02, targets)).astype(np.float32)

    print(f"[Train] 有效胜负样本 {len(gids)}（{len(uniq_gids)} 局）-> 训练 {tr_mask.sum()} / 验证 {val_mask.sum()} | "
          f"Texel K={eval_scale:.0f}, bias={ev_bias:.0f}, eval_w={eval_weight:.2f}")

    tr_ds = TensorDataset(
        torch.from_numpy(pat_me[tr_mask]),
        torch.from_numpy(pat_op[tr_mask]),
        torch.from_numpy(ctxs[tr_mask]),
        torch.from_numpy(targets[tr_mask]),
        torch.from_numpy(outcomes[tr_mask]),
    )
    va_ds = TensorDataset(
        torch.from_numpy(pat_me[val_mask]),
        torch.from_numpy(pat_op[val_mask]),
        torch.from_numpy(ctxs[val_mask]),
        torch.from_numpy(targets[val_mask]),
        torch.from_numpy(outcomes[val_mask]),
    )
    tr_loader = DataLoader(tr_ds, batch_size=batch_size, shuffle=True, drop_last=False)
    va_loader = DataLoader(va_ds, batch_size=1024, shuffle=False)

    class Connect6NNUE(nn.Module):
        def __init__(self):
            super().__init__()
            self.w_ft = nn.Parameter(torch.empty(N_PATTERNS, hidden_ft))
            self.b_ft = nn.Parameter(torch.zeros(hidden_ft))
            nn.init.kaiming_uniform_(self.w_ft, a=math.sqrt(5))
            with torch.no_grad():
                self.w_ft[0].zero_()
            self.drop = nn.Dropout(p=dropout)
            self.fc1 = nn.Linear(hidden_ft * 2 + GLOBAL_DIM, hidden1)
            self.fc2 = nn.Linear(hidden1, hidden2)
            self.fc3 = nn.Linear(hidden2, 1)

        def forward(self, p_me, p_op, ctx):
            # 双视角共享 Feature Transformer + SCReLU
            h_me = torch.clamp(p_me @ self.w_ft + self.b_ft, 0.0, 1.0)
            h_me = h_me * h_me
            h_op = torch.clamp(p_op @ self.w_ft + self.b_ft, 0.0, 1.0)
            h_op = h_op * h_op
            x = torch.cat([h_me, h_op, ctx], dim=-1)
            x = self.drop(x)
            z1 = torch.clamp(self.fc1(x), 0.0, 1.0)
            z1 = self.drop(z1)
            z2 = torch.clamp(self.fc2(z1), 0.0, 1.0)
            return self.fc3(z2).squeeze(-1)

    model = Connect6NNUE().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=lr * 0.02)
    loss_fn = nn.BCEWithLogitsLoss()

    best_val_loss = float("inf")
    best_state = None
    t0 = time.perf_counter()

    for ep in range(1, epochs + 1):
        model.train()
        tr_loss_sum = 0.0
        tr_n = 0
        for p_me, p_op, ctx, y, _ in tr_loader:
            p_me = p_me.to(device)
            p_op = p_op.to(device)
            ctx = ctx.to(device)
            y = y.to(device)

            optimizer.zero_grad(set_to_none=True)
            logit = model(p_me, p_op, ctx)
            loss = loss_fn(logit, y)
            loss.backward()
            optimizer.step()
            with torch.no_grad():
                model.w_ft[0].zero_()

            bs = len(y)
            tr_loss_sum += float(loss.item()) * bs
            tr_n += bs
        scheduler.step()

        model.eval()
        va_loss_sum = 0.0
        va_out_bce_sum = 0.0
        va_acc_sum = 0.0
        va_n = 0
        with torch.no_grad():
            for p_me, p_op, ctx, y, out_z in va_loader:
                p_me = p_me.to(device)
                p_op = p_op.to(device)
                ctx = ctx.to(device)
                y = y.to(device)
                out_z = out_z.to(device)
                logit = model(p_me, p_op, ctx)
                loss = loss_fn(logit, y)
                out_bce = loss_fn(logit, out_z)
                bs = len(y)
                va_loss_sum += float(loss.item()) * bs
                va_out_bce_sum += float(out_bce.item()) * bs
                va_n += bs
                pred = (logit > 0.0).float()
                va_acc_sum += float((pred == out_z).sum().item())

        tr_loss = tr_loss_sum / max(tr_n, 1)
        va_loss = va_loss_sum / max(va_n, 1)
        va_out_bce = va_out_bce_sum / max(va_n, 1)
        va_acc = va_acc_sum / max(va_n, 1) * 100.0
        if va_out_bce < best_val_loss:
            best_val_loss = va_out_bce
            best_state = {k: v.detach().cpu().numpy().copy() for k, v in model.state_dict().items()}

        if ep == 1 or ep % 5 == 0 or ep == epochs:
            print(f"  Epoch {ep:3d}/{epochs} | tr_loss={tr_loss:.4f} | va_loss={va_loss:.4f} | va_out_bce={va_out_bce:.4f} | va_acc={va_acc:.1f}%")

    # 导出轻量 .npz
    os.makedirs(os.path.dirname(os.path.abspath(out_model_path)), exist_ok=True)
    np.savez(
        out_model_path,
        w_ft=best_state["w_ft"].astype(np.float32),
        b_ft=best_state["b_ft"].astype(np.float32),
        w1=best_state["fc1.weight"].astype(np.float32),
        b1=best_state["fc1.bias"].astype(np.float32),
        w2=best_state["fc2.weight"].astype(np.float32),
        b2=best_state["fc2.bias"].astype(np.float32),
        w3=best_state["fc3.weight"].astype(np.float32),
        b3=best_state["fc3.bias"].astype(np.float32),
    )
    print(f"[Train] 完成！best_val_loss={best_val_loss:.4f}，耗时 {time.perf_counter() - t0:.1f}s，权重已保存至 {out_model_path}")

    # 自动校验 PyTorch 模型 vs NumPy 推理器数值完全一致
    model.load_state_dict({k: torch.from_numpy(v).to(device) for k, v in best_state.items()})
    model.eval()
    np_eval = _NNUEEvaluator(out_model_path)
    max_diff = 0.0
    check_n = min(64, len(gids))
    with torch.no_grad():
        for i in range(check_n):
            pt_l = float(model(
                torch.from_numpy(pat_me[i:i + 1]).to(device),
                torch.from_numpy(pat_op[i:i + 1]).to(device),
                torch.from_numpy(ctxs[i:i + 1]).to(device),
            ).item())
            np_l = np_eval.forward_logit(pats[i], tuple(ctxs[i].tolist()), int(movers[i]) == BLACK)
            max_diff = max(max_diff, abs(pt_l - np_l))
    print(f"[Verify] PyTorch vs NumPy 推理最大误差: {max_diff:.2e} (score scale={NNUE_SCORE_SCALE})")
    assert max_diff < 1e-4, f"NNUE 数值不一致: max_diff={max_diff}"


def main():
    ap = argparse.ArgumentParser(description="Connect6 NNUE 数据采集与 PyTorch GPU 训练")
    ap.add_argument("--games", type=int, default=200, help="采集对局数（默认 200）")
    ap.add_argument("--size", type=int, default=19, help="棋盘大小（默认 19）")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) - 2), help="并发采集进程数")
    ap.add_argument("--time-per-move", type=float, default=0.14, help="采集对弈时每步限时（秒）")
    ap.add_argument("--data", default="connect6/models/nnue_dataset.npz", help="数据集保存路径")
    ap.add_argument("--out", default=DEFAULT_MODEL_PATH, help="导出权重路径（默认 connect6/models/nnue_v1.npz）")
    ap.add_argument("--selfplay-model", default="", help="可选：已有 NNUE 权重路径，用于二轮自对弈强化")
    ap.add_argument("--append", action="store_true", help="将新采集局面追加到已有数据集")
    ap.add_argument("--skip-gen", action="store_true", help="跳过采集，直接用 --data 训练")
    ap.add_argument("--epochs", type=int, default=50, help="训练轮数（默认 50）")
    ap.add_argument("--batch-size", type=int, default=512, help="批大小（默认 512）")
    ap.add_argument("--lr", type=float, default=1.5e-3, help="初始学习率")
    ap.add_argument("--hidden-ft", type=int, default=64, help="特征变换层维度（默认 64）")
    ap.add_argument("--hidden1", type=int, default=48, help="隐藏层 1 维度（默认 48）")
    ap.add_argument("--hidden2", type=int, default=24, help="隐藏层 2 维度（默认 24）")
    ap.add_argument("--dropout", type=float, default=0.20, help="训练期 Dropout 比例")
    ap.add_argument("--weight-decay", type=float, default=5e-3, help="AdamW 权重衰减")
    ap.add_argument("--eval-weight", type=float, default=0.15, help="教师估值与终局胜负的混合权重 (0~1)")
    ap.add_argument("--seed", type=int, default=20261212, help="随机种子")
    args = ap.parse_args()

    if not args.skip_gen:
        generate_dataset(
            n_games=args.games,
            board_size=args.size,
            out_data_path=args.data,
            workers=args.workers,
            selfplay_model=args.selfplay_model or None,
            time_per_move=args.time_per_move,
            seed=args.seed,
            append=args.append,
        )

    train_model(
        data_path=args.data,
        out_model_path=args.out,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        hidden_ft=args.hidden_ft,
        hidden1=args.hidden1,
        hidden2=args.hidden2,
        dropout=args.dropout,
        weight_decay=args.weight_decay,
        eval_weight=args.eval_weight,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
