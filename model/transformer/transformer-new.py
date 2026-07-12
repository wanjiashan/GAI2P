"""LoFTR 相关的 Transformer 组件，附中文说明。
I2P_Transformer

与 ``transformer.py`` 功能一致，解释编码层如何执行自/交叉注意力并接入前馈网络。
"""

import copy
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List

from .linear_attention import FullAttention, LinearAttention


class LoFTREncoderLayer(nn.Module):
    """LocalFeatureTransformer 使用的单个编码层。

    先做多头注意力（根据输入决定自注意或交叉注意），再接轻量 MLP，均含残差与层归一化。
    """

    def __init__(self, d_model: int, nhead: int, attention: str = "full"):
        super().__init__()

        self.dim = d_model // nhead
        self.nhead = nhead

        # 多头注意力的线性投影
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.attention = LinearAttention() if attention == "linear" else FullAttention()
        self.merge = nn.Linear(d_model, d_model, bias=False)

        # 前馈网络
        self.mlp = nn.Sequential(
            nn.Linear(d_model * 2, d_model * 2, bias=False),
            nn.ReLU(True),
            nn.Linear(d_model * 2, d_model, bias=False),
        )

        # 归一化层
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor, source: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: 目标序列 [N, L, C]，需要被更新。
            source: 提供上下文的源序列 [N, S, C]（自注意时等同于 x）。
        Returns:
            更新后的目标序列 [N, L, C]。
        """
        bs = x.size(0)  # batch size
        query, key, value = x, source, source

        # 多头注意力输入，reshape 为 [N, length, nhead, dim]
        query = F.normalize(self.q_proj(query).view(bs, -1, self.nhead, self.dim))
        key = self.k_proj(key).view(bs, -1, self.nhead, self.dim)
        value = self.v_proj(value).view(bs, -1, self.nhead, self.dim)

        # 注意力输出并合并回 [N, L, C]
        message = self.attention(query, key, value)
        message = self.merge(message.view(bs, -1, self.nhead * self.dim))
        message = self.norm1(message)

        # 前馈模块并做残差
        message = self.mlp(torch.cat([x, message], dim=2))
        message = self.norm2(message)

        return x + message


class LocalFeatureTransformer(nn.Module):
    """LoFTR 的编码层堆叠。"""

    def __init__(self, D_MODEL: int, NHEAD: int, LAYER_NAMES: List[str], ATTENTION: str):
        super().__init__()

        self.d_model = D_MODEL
        self.nhead = NHEAD
        self.layer_names = LAYER_NAMES
        encoder_layer = LoFTREncoderLayer(D_MODEL, NHEAD, ATTENTION)
        self.layers = nn.ModuleList([copy.deepcopy(encoder_layer) for _ in range(len(self.layer_names))])
        self._reset_parameters()

    def _reset_parameters(self):
        # 线性层使用 Xavier 初始化，与原实现保持一致
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def forward(self, feat0: torch.Tensor, feat1: torch.Tensor):
        """
        Args:
            feat0: 序列 0 [N, L, C]
            feat1: 序列 1 [N, S, C]
        Returns:
            经过交替自/交叉注意力后的 (feat0, feat1)。
        """
        assert self.d_model == feat0.size(2), "源特征与 Transformer 维度必须一致"

        for layer, name in zip(self.layers, self.layer_names):
            if name == "self":
                feat0 = layer(feat0, feat0)
                feat1 = layer(feat1, feat1)
            elif name == "cross":
                feat0 = layer(feat0, feat1)
                feat1 = layer(feat1, feat0)
            else:
                raise KeyError(f"Unknown layer name: {name}")

        return feat0, feat1
