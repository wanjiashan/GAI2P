"""线性与全量注意力模块，附带中文说明。

本文件与 ``linear_attention.py`` 行为一致，只增加注释解释张量形状和每步计算原因。
"""

import torch
from typing import Optional
from torch.nn import Dropout, Module


def elu_feature_map(x: torch.Tensor) -> torch.Tensor:
    """线性注意力使用的特征映射：ELU + 1 确保值为正。"""
    return torch.nn.functional.elu(x) + 1


class LinearAttention(Module):
    """
    多头线性注意力，来源于
    “Transformers are RNNs: Fast Autoregressive Transformers with Linear Attention”。
    """

    def __init__(self, eps: float = 1e-6):
        super().__init__()
        self.feature_map = elu_feature_map
        self.eps = eps

    def forward(
        self,
        queries: torch.Tensor,
        keys: torch.Tensor,
        values: torch.Tensor,
        q_mask: Optional[torch.Tensor] = None,
        kv_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            queries: [N, L, H, D]
            keys:    [N, S, H, D]
            values:  [N, S, H, D]
            q_mask:  可选，query 掩码 [N, L]
            kv_mask: 可选，key/value 掩码 [N, S]
        Returns:
            queried_values: [N, L, H, D]
        """
        Q = self.feature_map(queries)
        K = self.feature_map(keys)

        # 掩码位置置零，避免影响求和
        if q_mask is not None:
            Q = Q * q_mask[:, :, None, None]
        if kv_mask is not None:
            K = K * kv_mask[:, :, None, None]
            values = values * kv_mask[:, :, None, None]

        # 按序列长度归一，避免 fp16 溢出
        v_length = values.size(1)
        values = values / v_length

        # 预计算 K^T @ V 提升效率: [N, H, D, V]
        KV = torch.einsum("nshd,nshv->nhdv", K, values)

        # Z 为归一化项，累加所有 key: [N, L, H]
        Z = 1 / (torch.einsum("nlhd,nhd->nlh", Q, K.sum(dim=1)) + self.eps)

        # 最终输出: Q(KV) 乘以 Z，再乘回 v_length
        queried_values = torch.einsum("nlhd,nhdv,nlh->nlhv", Q, KV, Z) * v_length
        return queried_values.contiguous()


class FullAttention(Module):
    """标准的多头缩放点积注意力。"""

    def __init__(self, use_dropout: bool = False, attention_dropout: float = 0.1):
        super().__init__()
        self.use_dropout = use_dropout
        self.dropout = Dropout(attention_dropout)

    def forward(self, queries: torch.Tensor, keys: torch.Tensor, values: torch.Tensor) -> torch.Tensor:
        """
        Args:
            queries: [N, L, H, D]
            keys:    [N, S, H, D]
            values:  [N, S, H, D]
        Returns:
            queried_values: [N, L, H, D]
        """
        # 计算源序列上的注意力 logits
        QK = torch.einsum("nlhd,nshd->nlsh", queries, keys)

        # 按 sqrt(D) 缩放后在源长度维做 softmax
        softmax_temp = 1.0 / queries.size(3) ** 0.5
        A = torch.softmax(softmax_temp * QK, dim=2)
        if self.use_dropout:
            A = self.dropout(A)

        # 将注意力权重作用到 value
        queried_values = torch.einsum("nlsh,nshd->nlhd", A, values)
        return queried_values.contiguous()
