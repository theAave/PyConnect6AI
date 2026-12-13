# -*- coding: utf-8 -*-
"""策略网络引导的 Alpha-Beta（Policy-Guided Alpha-Beta）。

在 alphabetav10 / nnue 的搜索骨架上，用一个从教师搜索蒸馏出来的卷积策略网络
（connect6/policy_net.py，训练脚本 train_policy.py）来生成和排序浅层候选着法：

1. 两阶段两子策略：先算第一子分布 p1，再对前 M 个第一子批量算第二子条件分布 p2(.|a)，
   两子组合得分 = logsumexp(log p1(a) + log p2(b|a), log p1(b) + log p2(a|b))。
2. 只在浅层（ply <= policy_ply）的平静 / 单威胁节点使用网络：
   - 候选集合 = 网络推荐组合 ∪ 原启发式组合（TT 着法、Killer、协同对等全保留）；
   - 排序 = TT 着法优先，其余按网络联合对数概率；
   - 双威胁（t==2，至多 4 解）与更深的节点仍走原启发式，保持速度。
3. 战术层完全保留：精确威胁分析、健全 DTSS 算杀、预防性防守、静态延伸都不变，
   网络只负责“在哪些着法上花搜索时间”。
4. 网络输出按局面哈希缓存（跨回合保留），迭代加深的重复访问不会重复推理。

没有安装 PyTorch 或找不到模型文件时，自动退化为原引擎行为（插件仍可正常加载）。

用法：
  make_player("policyab")                 # alphabetav10 估值 + 策略网络
  make_player("policyab:8:10:6")          # 深度 8、宽度 10、限时 6s
  make_player("policynnue:8:10:6")        # nnue 估值 + 策略网络
"""

import math
import os
import time

from .alphabetav10 import AlphaBetav10AI
from .nnue_ab import NNUEAlphaBetaAI
from ..game import EMPTY

DEFAULT_POLICY_PATH = os.path.normpath(
    os.path.join(os.path.dirname(__file__), "..", "models", "policy_v2.pt")
)
_LOG2 = math.log(2.0)


class _PolicyRunner:
    """策略网络推理器（懒加载 PyTorch；失败时 ready=False）。"""

    def __init__(self, path, device="auto", threads=1):
        self.ready = False
        self.reason = ""
        if not path or not os.path.isfile(path):
            self.reason = f"找不到策略模型 {path}"
            return
        try:
            import torch
            import torch.nn.functional as F
            from ..policy_net import load_policy
        except Exception as e:  # 无 PyTorch 环境
            self.reason = f"无法导入 PyTorch: {e}"
            return
        import numpy as np
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        torch.set_num_threads(max(1, int(threads)))
        self.torch = torch
        self.np = np
        self.F = F
        self.device = device
        self.net = load_policy(path, device)
        self.graphs = {}          # batch -> (graph, own, opp, flag, out)
        self.graph_n = None
        self.use_graphs = (device == "cuda")
        self.ready = True

    _BUCKETS = (1, 4, 8, 16)

    def _graph_for(self, B, n):
        """CUDA Graph 捕获：把 ~200 个小 kernel 的启动开销压成一次 replay。"""
        torch = self.torch
        if self.graph_n != n:
            self.graphs.clear()
            self.graph_n = n
        g = self.graphs.get(B)
        if g is not None:
            return g
        dev = self.device
        own = torch.zeros(B, n, n, device=dev)
        opp = torch.zeros(B, n, n, device=dev)
        flag = torch.zeros(B, device=dev)
        with torch.no_grad():
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                for _ in range(3):
                    self.F.log_softmax(self.net(own, opp, flag).float(), dim=1)
            torch.cuda.current_stream().wait_stream(s)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                out = self.F.log_softmax(self.net(own, opp, flag).float(), dim=1)
        g = (graph, own, opp, flag, out)
        self.graphs[B] = g
        return g

    def log_probs(self, board, color, n, firsts):
        """firsts: 每个样本预先落下的己方第一子（-1 表示第一子阶段）。返回 (B, n*n) 的 log 概率。"""
        np = self.np
        torch = self.torch
        B = len(firsts)
        bd = np.asarray(board, dtype=np.int8)
        own1 = (bd == color).astype(np.float32)
        opp1 = (bd == 3 - color).astype(np.float32)
        PB = B
        if self.use_graphs:
            for k in self._BUCKETS:
                if k >= B:
                    PB = k
                    break
        own = np.repeat(own1[None, :], PB, axis=0)
        opp = np.repeat(opp1[None, :], PB, axis=0)
        flag = np.zeros(PB, dtype=np.float32)
        for i, f in enumerate(firsts):
            if f >= 0:
                own[i, f] = 1.0
                flag[i] = 1.0
        own_t = torch.from_numpy(own).view(PB, n, n)
        opp_t = torch.from_numpy(opp).view(PB, n, n)
        flag_t = torch.from_numpy(flag)
        if self.use_graphs and PB in self._BUCKETS:
            try:
                graph, s_own, s_opp, s_flag, s_out = self._graph_for(PB, n)
                s_own.copy_(own_t, non_blocking=True)
                s_opp.copy_(opp_t, non_blocking=True)
                s_flag.copy_(flag_t, non_blocking=True)
                graph.replay()
                return s_out[:B].cpu().numpy()
            except Exception as e:  # 捕获失败则退回普通推理
                print(f"[policy] CUDA Graph 不可用，退回普通推理: {e}")
                self.use_graphs = False
        with torch.inference_mode():
            dev = self.device
            lg = self.net(own_t.to(dev), opp_t.to(dev), flag_t.to(dev))
            return self.F.log_softmax(lg.float(), dim=1)[:B].cpu().numpy()


class PolicyGuidedMixin:
    """把策略网络接入 AlphaBetav10AI 系引擎的混入类（需放在 MRO 中引擎类之前）。"""

    POLICY_TOP_FIRST = 8      # 平静节点：展开的第一子数量
    POLICY_TOP_SECOND = 6     # 每个第一子取的第二子数量
    ROOT_ATTACK_SLOTS = 4     # 根节点为双威胁进攻着法预留的位置
    CACHE_MAX = 300_000

    def _policy_setup(self, model_path, policy_ply, device, threads, policy_width=0):
        self.policy_ply = int(policy_ply)
        self.policy_width = int(policy_width)
        self.policy_path = model_path if model_path else DEFAULT_POLICY_PATH
        self.policy = _PolicyRunner(self.policy_path, device=device, threads=threads)
        if not self.policy.ready:
            print(f"[{self.name}] 策略网络不可用（{self.policy.reason}），退化为原引擎。")
        self.policy_cache = {}
        self.policy_calls = 0
        self.policy_time = 0.0

    # ---------- 网络推理与两子组合打分 ----------
    def _policy_info(self, color, t, blocks):
        """返回 (lp1, pair_scores)；lp1 为第一子 log 概率（list），pair_scores: {(a,b): score}。"""
        key = (self.hash, color)
        hit = self.policy_cache.get(key)
        if hit is not None:
            return hit
        ts = time.perf_counter()
        N = self.N
        board = self.board
        pr = self.policy
        if t == 1:
            firsts = [-1] + list(blocks)
            out = pr.log_probs(board, color, N, firsts)
            lp1 = out[0]
            seconds = [(blk, out[i + 1]) for i, blk in enumerate(blocks)]
        else:
            lp1 = pr.log_probs(board, color, N, [-1])[0]
            cand = [i for i in self.cand_set]
            if len(cand) > self.POLICY_TOP_FIRST:
                cand.sort(key=lambda i: -lp1[i])
                cand = cand[:self.POLICY_TOP_FIRST]
            if not cand:
                cand = [int(lp1.argmax())]
            out = pr.log_probs(board, color, N, cand)
            seconds = [(a, out[i]) for i, a in enumerate(cand)]

        k2 = self.POLICY_TOP_SECOND
        terms = {}
        for a, lp2 in seconds:
            base = float(lp1[a])
            # 仅在 cand_set（有邻子的空点）+ 网络 top 中挑第二子
            order = lp2.argsort()[::-1]
            got = 0
            for b in order:
                b = int(b)
                if b == a or board[b] != EMPTY:
                    continue
                mv = (a, b) if a < b else (b, a)
                terms.setdefault(mv, []).append(base + float(lp2[b]))
                got += 1
                if got >= k2:
                    break
        pair_scores = {}
        for mv, vs in terms.items():
            if len(vs) >= 2:
                m = max(vs)
                pair_scores[mv] = m + math.log(sum(math.exp(v - m) for v in vs))
            else:
                pair_scores[mv] = vs[0] + _LOG2
        res = (lp1, pair_scores)
        if len(self.policy_cache) >= self.CACHE_MAX:
            self.policy_cache.clear()
        self.policy_cache[key] = res
        self.policy_calls += 1
        self.policy_time += time.perf_counter() - ts
        return res

    def _policy_score(self, mv, lp1, pair_scores):
        s = pair_scores.get(mv)
        if s is None:
            s = float(lp1[mv[0]]) + float(lp1[mv[1]])
        return s

    # ---------- 覆盖走法生成 ----------
    def _gen_moves(self, color, ply=0, tt_move=None, include_synergy=True):
        moves, t = super()._gen_moves(color, ply=ply, tt_move=tt_move, include_synergy=include_synergy)
        if t >= 2 or ply > self.policy_ply or not self.policy.ready:
            return moves, t
        blocks = self._analyze_threats(color)[1] if t == 1 else ()
        lp1, pair_scores = self._policy_info(color, t, blocks)

        b = self.board
        seen = set(moves)
        merged = list(moves)
        for mv in pair_scores:
            if mv not in seen and b[mv[0]] == EMPTY and b[mv[1]] == EMPTY:
                if t == 1 and mv[0] not in blocks and mv[1] not in blocks:
                    continue
                seen.add(mv)
                merged.append(mv)
        tt_norm = None
        if tt_move is not None:
            tt_norm = tt_move if tt_move[0] < tt_move[1] else (tt_move[1], tt_move[0])
        scored = []
        for mv in merged:
            sc = 1e9 if mv == tt_norm else self._policy_score(mv, lp1, pair_scores)
            scored.append((sc, mv))
        scored.sort(key=lambda x: -x[0])
        out = [mv for _, mv in scored]
        if self.policy_width > 0 and ply > 0:
            out = out[:self.policy_width]
        return out, t

    def _policy_sort(self, moves, color, t, blocks=()):
        if not self.policy.ready or not moves:
            return list(moves)
        lp1, ps = self._policy_info(color, t, blocks)
        return sorted(moves, key=lambda m: -self._policy_score(m, lp1, ps))

    # ---------- 根节点决策（流程同 alphabetav10，仅根排序/候选改为策略网络） ----------
    def get_moves(self, game, color, n_stones):
        self._t0 = time.perf_counter()
        self._deadline = self._t0 + self.time_limit
        self._dtss_deadline = self._deadline
        self._nodes = 0

        self._sync(game)
        if n_stones <= 0:
            return []
        if self.total_stones == 0 or n_stones == 1:
            return super().get_moves(game, color, n_stones)

        self.tt.clear()
        self.dtss_tt.clear()
        self.killers.clear()
        self.history.clear()
        opp = 3 - color

        win_mv = self._can_win(color)
        if win_mv is not None:
            return [self.rc[win_mv[0]], self.rc[win_mv[1]]]

        # ---- 被威胁：精确防守集合 + 反向 DTSS 安全过滤 + AB 择优 ----
        t, blocks = self._analyze_threats(color)
        if t > 0:
            if t == 2:
                defs = sorted(blocks, key=lambda m: -self._pair_delta(m[0], m[1], color))
            elif t == 1:
                defs, _ = self._gen_moves(color, ply=0, include_synergy=True)  # 已按策略网络排序
            else:
                defs = self._many_threats_best_pairs(color, limit=6)
            if not defs:
                e1 = self._any_empty()
                return [self.rc[e1], self.rc[self._any_empty(skip=e1)]]
            if len(defs) == 1:
                return [self.rc[defs[0][0]], self.rc[defs[0][1]]]

            safe_defs = []
            def_deadline = min(self._t0 + 0.45 * self.time_limit, self._deadline - 0.5)
            for mv in defs[:12]:
                if safe_defs and time.perf_counter() >= def_deadline:
                    break
                self._do(mv, color)
                t_opp, _ = self._analyze_threats(opp)
                if t_opp >= 3:
                    self._undo(mv, color)
                    return [self.rc[mv[0]], self.rc[mv[1]]]
                broken = False
                if t_opp == 0:
                    broken = self._opp_can_dtss(opp, self.DTSS_DEF_DEPTHS, def_deadline)
                self._undo(mv, color)
                if not broken:
                    safe_defs.append(mv)
            pool = safe_defs if safe_defs else defs
            if len(pool) == 1:
                return [self.rc[pool[0][0]], self.rc[pool[0][1]]]
            best_mv = self._iterative_deepening(color, pool)
            return [self.rc[best_mv[0]], self.rc[best_mv[1]]]

        # ---- 平静：原料预警 + 双向 DTSS 竞速（同 v10） ----
        if self._opp_has_material(opp):
            opp_has_win = False
            warn_deadline = min(self._t0 + self.DTSS_WARN_BUDGET * self.time_limit, self._deadline - 0.5)
            self._dtss_deadline = warn_deadline
            for d in self.DTSS_WARN_DEPTHS:
                if time.perf_counter() >= warn_deadline:
                    break
                won_me, mv_me, to_me = self._run_dtss(d, color, color)
                if won_me and mv_me is not None:
                    return [self.rc[mv_me[0]], self.rc[mv_me[1]]]
                won_op, _, to_op = self._run_dtss(d, opp, opp)
                if won_op:
                    opp_has_win = True
                    break
                if to_me or to_op:
                    break
            self._dtss_deadline = self._deadline
            if opp_has_win:
                pool = self._preemptive_defense(color, opp)
                if pool:
                    if len(pool) == 1:
                        mv = pool[0]
                    else:
                        mv = self._iterative_deepening(color, self._policy_sort(pool, color, 0))
                    return [self.rc[mv[0]], self.rc[mv[1]]]

        atk_deadline = min(self._t0 + self.DTSS_ATTACK_BUDGET * self.time_limit, self._deadline - 0.5)
        self._dtss_deadline = atk_deadline
        for d in self.DTSS_ATTACK_DEPTHS:
            if time.perf_counter() >= atk_deadline:
                break
            won, mv, timed_out = self._run_dtss(d, color, color)
            if won and mv is not None:
                return [self.rc[mv[0]], self.rc[mv[1]]]
            if timed_out:
                break
        self._dtss_deadline = self._deadline

        # ---- 迭代加深 AB：根候选 = 策略网络排序 + 预留少量双威胁进攻位 ----
        root_moves, _ = self._gen_moves(color, ply=0, include_synergy=True)
        atks = self._two_threats_attack_moves(color)
        if atks:
            for reply_cnt, _, mv in atks[:6]:
                if reply_cnt == 0:
                    return [self.rc[mv[0]], self.rc[mv[1]]]
            head = root_moves[:max(self.root_width - self.ROOT_ATTACK_SLOTS, 1)]
            seen = set(head)
            extra = []
            for _, _, mv in atks[:6]:
                if mv not in seen and len(extra) < self.ROOT_ATTACK_SLOTS:
                    extra.append(mv)
                    seen.add(mv)
            root_moves = head + extra + [m for m in root_moves if m not in seen]
        if not root_moves:
            e1 = self._any_empty()
            return [self.rc[e1], self.rc[self._any_empty(skip=e1)]]
        best_mv = self._iterative_deepening(color, root_moves)
        return [self.rc[best_mv[0]], self.rc[best_mv[1]]]


class PolicyABAI(PolicyGuidedMixin, AlphaBetav10AI):
    """alphabetav10 估值 + 策略网络引导排序。"""

    name = "policyab"

    def __init__(self, depth=8, width=10, time_limit=10.0, policy_ply=2, policy_width=0, model_path=None,
                 device="auto", threads=1, top_single=18, node_width=10, seed=20260820):
        AlphaBetav10AI.__init__(self, depth=depth, width=width, time_limit=time_limit,
                                top_single=top_single, node_width=node_width, seed=seed)
        self._policy_setup(model_path, policy_ply, device, threads, policy_width)


class PolicyNNUEAI(PolicyGuidedMixin, NNUEAlphaBetaAI):
    """nnue 估值 + 策略网络引导排序。"""

    name = "policynnue"

    def __init__(self, depth=8, width=10, time_limit=10.0, policy_ply=2, policy_width=0, model_path=None,
                 device="auto", threads=1, nnue_model=None, top_single=18, node_width=10,
                 seed=20260820):
        NNUEAlphaBetaAI.__init__(self, depth=depth, width=width, time_limit=time_limit,
                                 model_path=nnue_model, top_single=top_single,
                                 node_width=node_width, seed=seed)
        self._policy_setup(model_path, policy_ply, device, threads, policy_width)
