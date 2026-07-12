"""位置编码工具的中文注释版。

与 ``position_encoding.py`` 功能一致，说明各类位置编码如何为坐标或图像生成位置相关特征。
"""

import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class PositionEmbeddingCoordsSine(nn.Module):
    """连续坐标的正余弦编码，可推广到任意维度。

    参数:
        n_dim: 输入空间维度数（如 XY 为 2）。
        d_model: 输出的总嵌入维度。
        temperature: 频率几何级数的底数。
        scale: 编码前坐标的缩放系数（可选）。
    """

    def __init__(self, n_dim: int = 1, d_model: int = 64, temperature: float = 10000, scale=None):
        super().__init__()

        self.n_dim = n_dim
        # 确保每个维度的特征数为偶数
        self.num_pos_feats = d_model // n_dim // 2 * 2
        self.temperature = temperature
        self.padding = d_model - self.num_pos_feats * self.n_dim

        if scale is None:
            scale = 1.0
        self.scale = scale * 2 * math.pi

    def forward(self, xyz: torch.Tensor) -> torch.Tensor:
        """
        Args:
            xyz: 输入坐标 (..., n_dim)
        Returns:
            pos_emb: 位置编码 (..., d_model)
        """
        assert xyz.shape[-1] == self.n_dim

        # 频率的几何级数
        dim_t = torch.arange(self.num_pos_feats, dtype=torch.float32, device=xyz.device)
        dim_t = self.temperature ** (2 * torch.div(dim_t, 2, rounding_mode="trunc") / self.num_pos_feats)

        # 对每个空间维度生成正余弦特征
        xyz = xyz * self.scale
        pos_divided = xyz.unsqueeze(-1) / dim_t
        pos_sin = pos_divided[..., 0::2].sin()
        pos_cos = pos_divided[..., 1::2].cos()
        pos_emb = torch.stack([pos_sin, pos_cos], dim=-1).reshape(*xyz.shape[:-1], -1)

        # 用 0 填充到指定的 d_model
        pos_emb = F.pad(pos_emb, (0, self.padding))
        return pos_emb


class PositionEmbeddingLearned(nn.Module):
    """基于 MLP 的可学习绝对位置编码，输入为连续坐标。"""

    def __init__(self, n_dim: int = 1, d_model: int = 64):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(n_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 64),
            nn.ReLU(),
            nn.Linear(64, 128),
            nn.ReLU(),
            nn.Linear(128, 256),
            nn.ReLU(),
            nn.Linear(256, d_model),
        )

    def forward(self, xyz: torch.Tensor) -> torch.Tensor:
        return self.mlp(xyz)


class SinusoidalPositionalEmbedding(nn.Module):
    """Geotransformer 使用的 1D 正余弦位置编码。"""

    def __init__(self, d_model: int):
        super().__init__()
        if d_model % 2 != 0:
            raise ValueError(f"Sinusoidal positional encoding with odd d_model: {d_model}")
        self.d_model = d_model
        div_indices = torch.arange(0, d_model, 2).float()
        div_term = torch.exp(div_indices * (-np.log(10000.0) / d_model))
        # register_buffer 让频率表随模块迁移设备，不计为参数
        self.register_buffer("div_term", div_term)

    def forward(self, emb_indices: torch.Tensor) -> torch.Tensor:
        r"""正余弦位置编码。

        Args:
            emb_indices: 位置索引张量 (*)
        Returns:
            embeddings: 形状 (*, d_model)
        """
        input_shape = emb_indices.shape
        omegas = emb_indices.view(-1, 1, 1) * self.div_term.view(1, -1, 1)  # (-1, d_model/2, 1)
        sin_embeddings = torch.sin(omegas)
        cos_embeddings = torch.cos(omegas)
        embeddings = torch.cat([sin_embeddings, cos_embeddings], dim=2)  # (-1, d_model/2, 2)
        embeddings = embeddings.view(*input_shape, self.d_model)  # (*, d_model)
        # detach 避免对固定的正余弦表求梯度
        embeddings = embeddings.detach()
        return embeddings


class LearnablePositionalEmbedding(nn.Module):
    """查表式可学习位置编码，带层归一化。"""

    def __init__(self, num_embeddings: int, embedding_dim: int):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.embeddings = nn.Embedding(num_embeddings, embedding_dim)  # (L, D)
        self.norm = nn.LayerNorm(embedding_dim)

    def forward(self, emb_indices: torch.Tensor) -> torch.Tensor:
        r"""可学习位置编码。

        输入索引会被截断到合法范围。

        Args:
            emb_indices: 位置的 LongTensor (*)
        Returns:
            embeddings: 形状 (*, embedding_dim)
        """
        input_shape = emb_indices.shape
        emb_indices = emb_indices.view(-1)
        max_emd_indices = torch.full_like(emb_indices, self.num_embeddings - 1)
        emb_indices = torch.minimum(emb_indices, max_emd_indices)
        embeddings = self.embeddings(emb_indices)  # (*, D)
        embeddings = self.norm(embeddings)
        embeddings = embeddings.view(*input_shape, self.embedding_dim)
        return embeddings


class PositionEncodingSine(nn.Module):
    """LoFTR 风格的 2D 正余弦位置编码，应用于特征图。"""

    def __init__(self, d_model: int, max_shape=(256, 256), temp_bug_fix: bool = True):
        """
        Args:
            max_shape: 预期的最大空间尺寸 (H, W)。
            temp_bug_fix: 是否采用 LoFTR 原始实现的 bug 兼容模式（改变频率计算的除数）。
        """
        super().__init__()

        pe = torch.zeros((d_model, *max_shape))
        y_position = torch.ones(max_shape).cumsum(0).float().unsqueeze(0)
        x_position = torch.ones(max_shape).cumsum(1).float().unsqueeze(0)
        if temp_bug_fix:
            div_term = torch.exp(torch.arange(0, d_model // 2, 2).float() * (-math.log(10000.0) / (d_model // 2)))
        else:  # 原始（存在 bug）的实现，用于兼容
            div_term = torch.exp(torch.arange(0, d_model // 2, 2).float() * (-math.log(10000.0) / d_model // 2))
        div_term = div_term[:, None, None]  # [C//4, 1, 1]

        # 按 x/y 轴交替填充 sin/cos
        pe[0::4, :, :] = torch.sin(x_position * div_term)
        pe[1::4, :, :] = torch.cos(x_position * div_term)
        pe[2::4, :, :] = torch.sin(y_position * div_term)
        pe[3::4, :, :] = torch.cos(y_position * div_term)

        # 作为 buffer 存储，随模型迁移设备但不计为参数
        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)  # [1, C, H, W]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: 特征图 [N, C, H, W]
        Returns:
            在通道维加上位置编码后的特征图
        """
        return x + self.pe[:, :, : x.size(2), : x.size(3)]
