# -*- coding: utf-8 -*-
"""Connect6 NNUE 特征编码与规范化路模式表（纯标准库，训练与推理共享）。

将每条合法 6 格路的状态（6 个格点 × {空=0, 黑=1, 白=2}）编码为 0..728 的 3 进制整数，
再按左右镜像对称规范化为 0..377（共 378 种规范模式，0 为全空路），
并提供黑白视角互换置换表 SWAP_CANON（满足精确对合性）。
"""

from .game import EMPTY, BLACK, WHITE

N_RAW_CODES = 729  # 3 ** 6
POW3 = (1, 3, 9, 27, 81, 243)
GLOBAL_DIM = 18
PAT_SCALE = 1.0 / 16.0
NNUE_SCORE_SCALE = 2500.0

# 路数归一化尺度（1..5 路）
ROAD_SCALES = (1.0, 25.0, 12.0, 6.0, 3.0, 2.0)


def _build_pattern_tables():
    rev_raw = [0] * N_RAW_CODES
    swap_raw = [0] * N_RAW_CODES
    for code in range(N_RAW_CODES):
        x = code
        digits = [0] * 6
        for k in range(6):
            digits[k] = x % 3
            x //= 3
        r = 0
        s = 0
        for k in range(6):
            d = digits[5 - k]
            r += d * POW3[k]
            d0 = digits[k]
            sd = 0 if d0 == 0 else (3 - d0)
            s += sd * POW3[k]
        rev_raw[code] = r
        swap_raw[code] = s

    canon_map = {}
    code_to_canon = [0] * N_RAW_CODES
    canon_to_rep = []
    for code in range(N_RAW_CODES):
        rep = code if code <= rev_raw[code] else rev_raw[code]
        cid = canon_map.get(rep)
        if cid is None:
            cid = len(canon_to_rep)
            canon_map[rep] = cid
            canon_to_rep.append(rep)
        code_to_canon[code] = cid

    n_canon = len(canon_to_rep)
    swap_canon = [0] * n_canon
    for cid, rep in enumerate(canon_to_rep):
        swap_canon[cid] = code_to_canon[swap_raw[rep]]

    return tuple(code_to_canon), tuple(swap_canon), n_canon


CODE_TO_CANON, SWAP_CANON, N_PATTERNS = _build_pattern_tables()


def extract_global_ctx(buckets, cross3_me, live2_me, cross3_op, live2_op,
                       mover, t_self, pos_diff, total_stones, n2):
    """构造 18 维全局战术上下文特征（严格以当前行棋方 mover 为视角）。"""
    if mover == BLACK:
        r_me = (len(buckets[1][0]), len(buckets[2][0]), len(buckets[3][0]),
                len(buckets[4][0]), len(buckets[5][0]))
        r_op = (len(buckets[0][1]), len(buckets[0][2]), len(buckets[0][3]),
                len(buckets[0][4]), len(buckets[0][5]))
        p_diff = pos_diff
    else:
        r_me = (len(buckets[0][1]), len(buckets[0][2]), len(buckets[0][3]),
                len(buckets[0][4]), len(buckets[0][5]))
        r_op = (len(buckets[1][0]), len(buckets[2][0]), len(buckets[3][0]),
                len(buckets[4][0]), len(buckets[5][0]))
        p_diff = -pos_diff

    return (
        r_me[0] / ROAD_SCALES[1],
        r_me[1] / ROAD_SCALES[2],
        r_me[2] / ROAD_SCALES[3],
        r_me[3] / ROAD_SCALES[4],
        r_me[4] / ROAD_SCALES[5],
        r_op[0] / ROAD_SCALES[1],
        r_op[1] / ROAD_SCALES[2],
        r_op[2] / ROAD_SCALES[3],
        r_op[3] / ROAD_SCALES[4],
        r_op[4] / ROAD_SCALES[5],
        cross3_me / 4.0,
        cross3_op / 4.0,
        live2_me / 6.0,
        live2_op / 6.0,
        1.0 if t_self == 1 else 0.0,
        1.0 if t_self >= 2 else 0.0,
        p_diff / 400.0,
        total_stones / float(max(n2, 1)),
    )
