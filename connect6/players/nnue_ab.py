# -*- coding: utf-8 -*-
"""NNUE + Alpha-Beta 六子棋 AI（继承 alphabetav10 搜索与健全 DTSS 引擎）。

特点：
1. 增量维护每条合法 6 格路的精确 3 进制模式编码与 378 维规范模式直方图（零浮点维护开销）。
2. 双视角特征变换器（Feature Transformer）+ SCReLU + 轻量 MLP，在叶子节点 O(1) 输出胜率对数几率。
3. 推理不依赖 PyTorch（仅加载轻量化 .npz 权重，支持 NumPy 加速与纯 Python 兜底），
   保证项目在无 PyTorch 环境下也能安全加载插件。
"""

import os

from .alphabetav10 import AlphaBetav10AI
from ..game import EMPTY, BLACK, WHITE
from ..nnue_features import (
    CODE_TO_CANON,
    SWAP_CANON,
    N_PATTERNS,
    POW3,
    PAT_SCALE,
    NNUE_SCORE_SCALE,
    extract_global_ctx,
)

try:
    import numpy as np
except ImportError:
    np = None

DEFAULT_MODEL_PATH = os.path.normpath(
    os.path.join(os.path.dirname(__file__), "..", "models", "nnue_v1.npz")
)


class _NNUEEvaluator:
    """轻量 NNUE 推理器（支持 NumPy 向量化与纯 Python 回退）。"""

    def __init__(self, weights_path):
        self.ready = False
        self.weights_path = weights_path
        if not weights_path or not os.path.isfile(weights_path):
            return
        if np is None:
            return
        data = np.load(weights_path)
        w_ft = np.asarray(data["w_ft"], dtype=np.float32)  # (378, H)
        b_ft = np.asarray(data["b_ft"], dtype=np.float32)  # (H,)
        w1 = np.asarray(data["w1"], dtype=np.float32)      # (H1, 2*H + G)
        b1 = np.asarray(data["b1"], dtype=np.float32)      # (H1,)
        w2 = np.asarray(data["w2"], dtype=np.float32)      # (H2, H1)
        b2 = np.asarray(data["b2"], dtype=np.float32)      # (H2,)
        w3 = np.asarray(data["w3"], dtype=np.float32).reshape(-1)  # (H2,)
        b3 = float(np.asarray(data["b3"], dtype=np.float32).reshape(-1)[0])

        # 强制第 0 行（全空路）为 0，确保棋盘尺寸无关
        w_ft = w_ft.copy()
        w_ft[0] = 0.0
        swap_idx = np.asarray(SWAP_CANON, dtype=np.int64)
        w_ft_swap = w_ft[swap_idx]

        # 预合并为双视角矩阵，单次 dot 同时完成我方与对方特征变换（并预先乘入 PAT_SCALE）
        self.w_ft_b = np.ascontiguousarray(np.concatenate([w_ft, w_ft_swap], axis=1) * PAT_SCALE)
        self.w_ft_w = np.ascontiguousarray(np.concatenate([w_ft_swap, w_ft], axis=1) * PAT_SCALE)
        self.b_ft_both = np.ascontiguousarray(np.concatenate([b_ft, b_ft], axis=0))

        self.h2_dim = w_ft.shape[1] * 2
        self.w1_acc = np.ascontiguousarray(w1[:, :self.h2_dim].T)  # (2H, H1)
        self.w1_ctx = np.ascontiguousarray(w1[:, self.h2_dim:].T)  # (G, H1)
        self.b1 = np.ascontiguousarray(b1)
        self.w2_t = np.ascontiguousarray(w2.T)                     # (H1, H2)
        self.b2 = np.ascontiguousarray(b2)
        self.w3 = np.ascontiguousarray(w3)
        self.b3 = b3
        self.ready = True

    def forward_logit(self, pat_cnt_f32, global_ctx_tuple, is_black_mover):
        w_ft = self.w_ft_b if is_black_mover else self.w_ft_w
        # Feature transformer + SCReLU: clamp(x, 0, 1)^2
        acc = pat_cnt_f32 @ w_ft
        acc += self.b_ft_both
        np.clip(acc, 0.0, 1.0, out=acc)
        acc *= acc

        ctx = np.asarray(global_ctx_tuple, dtype=np.float32)
        z1 = acc @ self.w1_acc
        z1 += ctx @ self.w1_ctx
        z1 += self.b1
        np.clip(z1, 0.0, 1.0, out=z1)

        z2 = z1 @ self.w2_t
        z2 += self.b2
        np.clip(z2, 0.0, 1.0, out=z2)

        return float(np.dot(z2, self.w3) + self.b3)


class NNUEAlphaBetaAI(AlphaBetav10AI):
    """NNUE + Alpha-Beta v10 引擎。

    用法：
        make_player("nnue")                      # 默认加载 connect6/models/nnue_v1.npz
        make_player("nnue:8:10:6")               # 深度 8, 宽度 10, 限时 6s
        make_player("nnue:8:10:6:custom.npz")    # 指定权重文件
    """

    name = "nnue"

    def __init__(self, depth=8, width=10, time_limit=10.0, model_path=None,
                 nnue_blend=1.0, top_single=18, node_width=10, seed=20260820):
        super().__init__(
            depth=depth, width=width, time_limit=time_limit,
            top_single=top_single, node_width=node_width, seed=seed,
        )
        self.model_path = model_path if model_path else DEFAULT_MODEL_PATH
        self.nnue_blend = float(nnue_blend)
        self.evaluator = _NNUEEvaluator(self.model_path)

        # 增量路模式状态
        self.point_road_pow3 = []
        self.road_code = []
        self.pat_cnt = [0] * N_PATTERNS
        self._pat_buf = np.zeros(N_PATTERNS, dtype=np.float32) if np is not None else None

    def _init_geometry(self, N):
        super()._init_geometry(N)
        pr_pow3 = [[] for _ in range(self.n2)]
        for rid, slots in enumerate(self.road_slots):
            for k, s in enumerate(slots):
                pr_pow3[s].append((rid, POW3[k]))
        self.point_road_pow3 = [tuple(x) for x in pr_pow3]
        self.road_code = [0] * len(self.road_slots)

    def _sync(self, game):
        super()._sync(game)
        # 重建每条路的精确 3 进制编码与规范模式直方图
        b = self.board
        c2c = CODE_TO_CANON
        n_roads = len(self.road_slots)
        rcodes = [0] * n_roads
        pcnt = [0] * N_PATTERNS
        for rid, slots in enumerate(self.road_slots):
            code = (
                b[slots[0]]
                + b[slots[1]] * 3
                + b[slots[2]] * 9
                + b[slots[3]] * 27
                + b[slots[4]] * 81
                + b[slots[5]] * 243
            )
            rcodes[rid] = code
            if code:
                pcnt[c2c[code]] += 1
        self.road_code = rcodes
        self.pat_cnt = pcnt
        if self._pat_buf is not None:
            self._pat_buf[:] = pcnt

    def _update_patterns(self, idx, delta_color):
        """落子 (+color) 或撤子 (-color) 时 O(24) 增量维护 road_code 与 pat_cnt。"""
        rcodes = self.road_code
        pcnt = self.pat_cnt
        c2c = CODE_TO_CANON
        buf = self._pat_buf
        if buf is not None:
            for rid, p3 in self.point_road_pow3[idx]:
                old_c = rcodes[rid]
                new_c = old_c + delta_color * p3
                rcodes[rid] = new_c
                oc = c2c[old_c]
                nc = c2c[new_c]
                if oc:
                    v = pcnt[oc] - 1
                    pcnt[oc] = v
                    buf[oc] = v
                if nc:
                    v = pcnt[nc] + 1
                    pcnt[nc] = v
                    buf[nc] = v
        else:
            for rid, p3 in self.point_road_pow3[idx]:
                old_c = rcodes[rid]
                new_c = old_c + delta_color * p3
                rcodes[rid] = new_c
                oc = c2c[old_c]
                nc = c2c[new_c]
                if oc:
                    pcnt[oc] -= 1
                if nc:
                    pcnt[nc] += 1

    def _place_stone(self, idx, color):
        super()._place_stone(idx, color)
        self._update_patterns(idx, color)

    def _remove_stone(self, idx, color):
        super()._remove_stone(idx, color)
        self._update_patterns(idx, -color)

    def extract_features(self, mover, t_self=0):
        """导出当前局面的 (pat_cnt_list, global_ctx_tuple)，供训练脚本采集样本。"""
        my_c3, my_l2 = self._count_tactical_features(mover)
        op_c3, op_l2 = self._count_tactical_features(3 - mover)
        ctx = extract_global_ctx(
            self.buckets, my_c3, my_l2, op_c3, op_l2,
            mover, t_self, self.pos_diff, self.total_stones, self.n2,
        )
        return self.pat_cnt[:], ctx

    def _evaluate_quiet(self, mover, t_self=0):
        if not self.evaluator.ready or self._pat_buf is None:
            return super()._evaluate_quiet(mover, t_self=t_self)

        my_c3, my_l2 = self._count_tactical_features(mover)
        op_c3, op_l2 = self._count_tactical_features(3 - mover)
        ctx = extract_global_ctx(
            self.buckets, my_c3, my_l2, op_c3, op_l2,
            mover, t_self, self.pos_diff, self.total_stones, self.n2,
        )
        logit = self.evaluator.forward_logit(self._pat_buf, ctx, mover == BLACK)
        nn_score = int(round(logit * NNUE_SCORE_SCALE))
        if self.nnue_blend >= 0.999:
            return nn_score
        hc = super()._evaluate_quiet(mover, t_self=t_self)
        return int(round(self.nnue_blend * nn_score + (1.0 - self.nnue_blend) * hc))
