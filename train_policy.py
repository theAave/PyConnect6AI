# -*- coding: utf-8 -*-
"""Connect6 策略网络训练（PyTorch，GPU 优先）。

数据来自 gen_policy_data.py（connect6/models/policy_data/part_*.npz）。
每条记录 (局面, 教师着法 a, b) 展开为三种样本：
  stage 0: 第一子，目标 = a、b 各 0.5
  stage 1: 已落 a，目标 = b
  stage 2: 已落 b，目标 = a
训练时在 GPU 上随机做 8 种二面体对称增广；按对局 ID 划分训练/验证集。

用法：
  python train_policy.py --epochs 30
  python train_policy.py --channels 48 --blocks 4 --out connect6/models/policy_small.pt
"""

import argparse
import glob
import math
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from connect6.policy_net import Connect6PolicyNet


def load_data(data_dir):
    files = sorted(glob.glob(os.path.join(data_dir, "part_*.npz")))
    if not files:
        raise SystemExit(f"在 {data_dir} 中没有找到 part_*.npz")
    parts = [np.load(f) for f in files]
    keys = ("boards", "colors", "a", "b", "threat", "gid")
    return {k: np.concatenate([p[k] for p in parts]) for k in keys}, len(files)


def symmetry_tables(n):
    """返回 (8, n*n) 的源索引表：new = old.gather(1, src[t])。"""
    tabs = []
    for t in range(8):
        src = np.zeros(n * n, dtype=np.int64)
        for r in range(n):
            for c in range(n):
                rr, cc = r, c
                if t & 1:
                    rr, cc = cc, rr
                if t & 2:
                    rr = n - 1 - rr
                if t & 4:
                    cc = n - 1 - cc
                src[rr * n + cc] = r * n + c
        tabs.append(src)
    return np.stack(tabs)


def build_batch(D, idx, stage, sym, n):
    """在 GPU 上构造一个 batch：返回 own, opp, flag, target(概率分布)。"""
    boards = D["boards"][idx].long()          # (B, n*n)
    col = D["colors"][idx].long().view(-1, 1)
    a = D["a"][idx].long()
    b = D["b"][idx].long()
    B = idx.shape[0]
    ar = torch.arange(B, device=boards.device)

    own = (boards == col).float()
    opp = (boards == (3 - col)).float()
    flag = (stage > 0).float()
    target = torch.zeros(B, n * n, device=boards.device)

    s0 = stage == 0
    s1 = stage == 1
    s2 = stage == 2
    target[ar[s0], a[s0]] = 0.5
    target[ar[s0], b[s0]] += 0.5
    own[ar[s1], a[s1]] = 1.0
    target[ar[s1], b[s1]] = 1.0
    own[ar[s2], b[s2]] = 1.0
    target[ar[s2], a[s2]] = 1.0

    if sym is not None:
        own = own.gather(1, sym)
        opp = opp.gather(1, sym)
        target = target.gather(1, sym)
    return own.view(B, n, n), opp.view(B, n, n), flag, target


@torch.no_grad()
def evaluate(net, D, val_idx, n, device, bs=1024):
    net.eval()
    tot = {"loss0": 0.0, "loss12": 0.0, "top1_first": 0, "pair_in_top6": 0, "top1_second": 0,
           "top3_second": 0, "n": 0, "q_top1": 0, "q_top6": 0, "q_n": 0}
    for st in range(0, len(val_idx), bs):
        idx = val_idx[st:st + bs]
        B = idx.shape[0]
        a = D["a"][idx].long()
        b = D["b"][idx].long()
        # stage 0
        own, opp, flag, tgt = build_batch(D, idx, torch.zeros(B, dtype=torch.long, device=device), None, n)
        lg = net(own, opp, flag).float()
        lp = F.log_softmax(lg, dim=1)
        tot["loss0"] += float(-(tgt * lp).sum(1).sum())
        top1 = lg.argmax(1)
        tot["top1_first"] += int(((top1 == a) | (top1 == b)).sum())
        top6 = lg.topk(6, dim=1).indices
        hit1 = (top1 == a) | (top1 == b)
        hit6 = (top6 == a[:, None]).any(1) & (top6 == b[:, None]).any(1)
        tot["pair_in_top6"] += int(hit6.sum())
        quiet = D["threat"][idx] == 0
        tot["q_top1"] += int((hit1 & quiet).sum())
        tot["q_top6"] += int((hit6 & quiet).sum())
        tot["q_n"] += int(quiet.sum())
        # stage 1（已落 a 选 b）
        own, opp, flag, tgt = build_batch(D, idx, torch.ones(B, dtype=torch.long, device=device), None, n)
        lg = net(own, opp, flag).float()
        lp = F.log_softmax(lg, dim=1)
        tot["loss12"] += float(-(tgt * lp).sum(1).sum())
        tot["top1_second"] += int((lg.argmax(1) == b).sum())
        tot["top3_second"] += int((lg.topk(3, dim=1).indices == b[:, None]).any(1).sum())
        tot["n"] += B
    n_ = max(tot["n"], 1)
    qn = max(tot["q_n"], 1)
    net.train()
    out = {k: v / n_ for k, v in tot.items() if not k.startswith("q_") and k != "n"}
    out["q_top1"] = tot["q_top1"] / qn
    out["q_top6"] = tot["q_top6"] / qn
    return out


def main():
    ap = argparse.ArgumentParser(description="Connect6 策略网络训练")
    ap.add_argument("--data-dir", default=os.path.join("connect6", "models", "policy_data"))
    ap.add_argument("--out", default=os.path.join("connect6", "models", "policy_v2.pt"))
    ap.add_argument("--channels", type=int, default=64)
    ap.add_argument("--blocks", type=int, default=6)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--val-frac", type=float, default=0.06)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--size", type=int, default=19)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    n = args.size

    raw, n_files = load_data(args.data_dir)
    M = len(raw["gid"])
    gids = np.unique(raw["gid"])
    rng.shuffle(gids)
    n_val_g = max(1, int(len(gids) * args.val_frac))
    val_g = set(gids[:n_val_g].tolist())
    is_val = np.array([g in val_g for g in raw["gid"]])
    tr_idx_np = np.nonzero(~is_val)[0]
    va_idx_np = np.nonzero(is_val)[0]
    th = raw["threat"]
    print(f"[Policy] {n_files} 个分块, {M} 条局面（{len(gids)} 局）| 训练 {len(tr_idx_np)} 验证 {len(va_idx_np)} | "
          f"t=0/1/2 占比 {np.mean(th == 0):.2f}/{np.mean(th == 1):.2f}/{np.mean(th == 2):.2f} | device={device}",
          flush=True)

    D = {k: torch.from_numpy(np.ascontiguousarray(v)).to(device) for k, v in raw.items()}
    tr_idx = torch.from_numpy(tr_idx_np).to(device)
    va_idx = torch.from_numpy(va_idx_np).to(device)
    sym_tab = torch.from_numpy(symmetry_tables(n)).to(device)

    net = Connect6PolicyNet(args.channels, args.blocks).to(device)
    n_params = sum(p.numel() for p in net.parameters())
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=args.wd)
    steps_per_epoch = max(1, math.ceil(len(tr_idx_np) * 2 / args.batch))
    total_steps = steps_per_epoch * args.epochs
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=total_steps,
                                                pct_start=0.08, div_factor=10, final_div_factor=100)
    use_amp = device == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    print(f"[Policy] 网络 {args.channels}ch x {args.blocks} blocks, 参数 {n_params / 1e3:.0f}k, "
          f"{args.epochs} epochs x {steps_per_epoch} steps", flush=True)

    best = None
    t0 = time.perf_counter()
    for ep in range(1, args.epochs + 1):
        run_loss = 0.0
        for _ in range(steps_per_epoch):
            idx = tr_idx[torch.randint(0, len(tr_idx), (args.batch,), device=device)]
            u = torch.rand(args.batch, device=device)
            stage = torch.where(u < 0.5, 0, torch.where(u < 0.75, 1, 2)).long()
            ts = torch.randint(0, 8, (args.batch,), device=device)
            sym = sym_tab[ts]
            own, opp, flag, tgt = build_batch(D, idx, stage, sym, n)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                lg = net(own, opp, flag)
            loss = -(tgt * F.log_softmax(lg.float(), dim=1)).sum(1).mean()
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            run_loss += float(loss.detach())
        m = evaluate(net, D, va_idx, n, device)
        val_loss = m["loss0"] + m["loss12"]
        tag = ""
        if best is None or val_loss < best:
            best = val_loss
            os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
            torch.save({"state_dict": net.state_dict(), "channels": args.channels, "blocks": args.blocks,
                        "meta": {"epoch": ep, "val": m, "positions": M}}, args.out)
            tag = " *"
        print(f"  ep {ep:3d} | train {run_loss / steps_per_epoch:.3f} | val L0 {m['loss0']:.3f} L1 {m['loss12']:.3f} | "
              f"第一子 top1 {m['top1_first'] * 100:.1f}% 两子∈top6 {m['pair_in_top6'] * 100:.1f}% | "
              f"第二子 top1 {m['top1_second'] * 100:.1f}% top3 {m['top3_second'] * 100:.1f}% | "
              f"平静局面(t=0) 第一子 top1 {m['q_top1'] * 100:.1f}% 两子∈top6 {m['q_top6'] * 100:.1f}% | "
              f"{time.perf_counter() - t0:.0f}s{tag}", flush=True)
    print(f"[Policy] 最优模型已保存：{args.out}", flush=True)


if __name__ == "__main__":
    main()
