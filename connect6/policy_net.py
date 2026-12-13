# -*- coding: utf-8 -*-
"""Connect6 策略网络（训练与推理共享，依赖 PyTorch）。

输入只有棋盘本身；“路特征”在网络内部用 conv2d / conv_transpose2d 精确计算，
训练与推理用的是同一段代码，不存在两边特征不一致的问题。

输入平面（16 通道，均以当前行棋方为视角）：
  0 己方棋子   1 对方棋子   2 空点   3 全 1（让网络感知棋盘边界）
  4 本回合第二子标志（1 = 已落第一子，正在选第二子）
  5..9   经过该空点、只含己方 m 子（m=1..5）的合法 6 格路条数（归一化）
  10..14 经过该空点、只含对方 m 子的合法 6 格路条数
  15     经过该空点的全空路条数
输出：N*N 个落点 logits（已落子位置由调用方屏蔽）。

两阶段用法：
  第一子：flag=0，目标 = 教师两子各 0.5
  第二子：把第一子作为己方棋子放上棋盘，flag=1，目标 = 教师另一子
  两子组合 (a, b) 的联合对数概率 = log p1(a) + log p2(b | a)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

IN_PLANES = 16
_ROAD_SCALE = (6.0, 3.0, 2.0, 1.0, 1.0)


def _line_kernels():
    h = torch.ones(1, 1, 1, 6)                       # 方向 (0, 1)
    v = torch.ones(1, 1, 6, 1)                       # 方向 (1, 0)
    d = torch.eye(6).view(1, 1, 6, 6)                # 方向 (1, 1)
    a = torch.flip(torch.eye(6), dims=[1]).view(1, 1, 6, 6)  # 方向 (1, -1)
    return [h, v, d, a]


class RoadFeatures(nn.Module):
    """精确计算每个点上经过的“纯己方 m 子路 / 纯对方 m 子路 / 全空路”数量。"""

    def __init__(self):
        super().__init__()
        for i, k in enumerate(_line_kernels()):
            self.register_buffer(f"k{i}", k)
            self.register_buffer(f"kg{i}", k.repeat(11, 1, 1, 1))  # 11 组 conv_transpose
        self.register_buffer("scale", torch.tensor(
            list(1.0 / s for s in _ROAD_SCALE) * 2 + [1.0 / 12.0]).view(1, 11, 1, 1))

    def forward(self, own, opp):
        # own / opp: (B, 1, N, N) float
        out = None
        for i in range(4):
            k = getattr(self, f"k{i}")
            kg = getattr(self, f"kg{i}")
            so = F.conv2d(own, k)
            sp = F.conv2d(opp, k)
            z_o = (sp == 0)
            z_p = (so == 0)
            masks = [(z_o & (so == m)) for m in range(1, 6)]
            masks += [(z_p & (sp == m)) for m in range(1, 6)]
            masks.append(z_o & z_p)
            mk = torch.cat(masks, dim=1).float()
            cov = F.conv_transpose2d(mk, kg, groups=11)
            out = cov if out is None else out + cov
        return out * self.scale


class _ResBlock(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.c1 = nn.Conv2d(c, c, 3, padding=1, bias=False)
        self.b1 = nn.BatchNorm2d(c)
        self.c2 = nn.Conv2d(c, c, 3, padding=1, bias=False)
        self.b2 = nn.BatchNorm2d(c)

    def forward(self, x):
        y = F.relu(self.b1(self.c1(x)))
        y = self.b2(self.c2(y))
        return F.relu(x + y)


class _GlobalPoolBlock(nn.Module):
    """KataGo 式全局池化偏置：让局部特征感知“全盘有没有紧急威胁”。"""

    def __init__(self, c):
        super().__init__()
        self.fc = nn.Linear(2 * c, c)

    def forward(self, x):
        g = torch.cat([x.mean(dim=(2, 3)), x.amax(dim=(2, 3))], dim=1)
        return F.relu(x + self.fc(g)[:, :, None, None])


class Connect6PolicyNet(nn.Module):
    def __init__(self, channels=64, blocks=6):
        super().__init__()
        self.channels = channels
        self.blocks = blocks
        self.roads = RoadFeatures()
        self.stem = nn.Sequential(
            nn.Conv2d(IN_PLANES, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels), nn.ReLU(inplace=True))
        body = []
        for i in range(blocks):
            body.append(_ResBlock(channels))
            if i == blocks // 2 - 1:
                body.append(_GlobalPoolBlock(channels))
        self.body = nn.Sequential(*body)
        self.head = nn.Sequential(
            nn.Conv2d(channels, 32, 1, bias=False), nn.BatchNorm2d(32), nn.ReLU(inplace=True),
            nn.Conv2d(32, 1, 1))

    def make_input(self, own, opp, flag):
        """own/opp: (B, N, N) float{0,1}；flag: (B,) float{0,1}。"""
        own = own.unsqueeze(1)
        opp = opp.unsqueeze(1)
        empty = 1.0 - own - opp
        ones = torch.ones_like(own)
        fl = flag.view(-1, 1, 1, 1).expand_as(own)
        rd = self.roads(own, opp) * empty
        return torch.cat([own, opp, empty, ones, fl, rd], dim=1)

    def forward(self, own, opp, flag):
        """返回 (B, N*N) logits，已对非空点施加 -1e4 屏蔽。"""
        x = self.make_input(own, opp, flag)
        empty = x[:, 2]
        x = self.body(self.stem(x))
        logits = self.head(x).flatten(1)
        return logits.masked_fill(empty.flatten(1) < 0.5, -1e4)


def load_policy(path, device="cpu"):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    net = Connect6PolicyNet(channels=ckpt.get("channels", 64), blocks=ckpt.get("blocks", 6))
    net.load_state_dict(ckpt["state_dict"])
    net.to(device).eval()
    return net
