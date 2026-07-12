"""用于像素到点/点到像素特征融合的交叉/自注意力模块。

本文件与 ``attention.py`` 功能一致，只增加中文注释，说明张量形状和计算流程，行为保持不变。
"""

from einops import rearrange
import numpy as np
import torch
import torch.nn as nn

# Geometry_Aware_CrossAttention
class P2I_CrossAttention(nn.Module):
    """
    将点集特征注入到图像特征图中的交叉注意力。

    参数:
        in_dim: 两个输入的通道数。
        out_dim: 注意力投影中使用的通道数。

    前向:
        feat0: 图像特征，形状 [B, C, W, H]，作为 query。
        feat1: 点特征，形状 [B, C, N]，作为 key/value。
        返回: 与 feat0 同形状的融合图像特征。
    """

    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.query_conv = nn.Linear(in_dim, out_dim)
        self.key_conv = nn.Linear(in_dim, out_dim)
        self.value_conv = nn.Linear(in_dim, out_dim)
        self.out_conv = nn.Linear(out_dim, out_dim)
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, feat0: torch.Tensor, feat1: torch.Tensor) -> torch.Tensor:
        # feat0: [B, C, W, H]，feat1: [B, C, N]
        batch_size, channels_img, width, height = feat0.size()
        _, channels_pts, num_pts = feat1.size()
        assert channels_img == channels_pts, "feat0 与 feat1 的通道数不一致"

        # 图像特征映射到 query: [B, W*H, C_out]
        proj_query = self.query_conv(rearrange(feat0, "b c w h -> b (w h) c"))

        # 点特征映射到 key: [B, N, C_out]
        proj_key = self.key_conv(rearrange(feat1, "b c n -> b n c"))

        # 注意力 logits: [B, W*H, N]
        energy = torch.bmm(proj_query, rearrange(proj_key, "b n c -> b c n"))

        # 针对每个像素位置对点做 softmax，并按 sqrt(dim) 缩放
        attention = self.softmax(energy) / channels_img ** 0.5

        # 值向量: [B, N, C_out]
        proj_value = self.value_conv(rearrange(feat1, "b c n -> b n c"))

        # 加权求和 -> [B, W*H, C_out]，再还原到特征图布局
        out = self.out_conv(torch.bmm(attention, proj_value))
        out = rearrange(out, "b (w h) c -> b c w h", w=width, h=height)

        # 残差连接保留原图像特征
        out = out + feat0
        return out


class I2P_CrossAttention(nn.Module):
    """
    将图像特征注入到点集表示中的交叉注意力。

    参数与 :class:`P2I_CrossAttention` 相同。

    前向:
        feat0: 点特征，形状 [B, C, N]，作为 query。
        feat1: 图像特征，形状 [B, C, W, H]，作为 key/value。
        返回: 与 feat0 同形状的融合点特征。
    """

    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.chanel_in = in_dim
        self.out_dim = out_dim
        self.query_conv = nn.Linear(in_dim, out_dim)
        self.key_conv = nn.Linear(in_dim, out_dim)
        self.value_conv = nn.Linear(in_dim, out_dim)
        self.out_conv = nn.Linear(out_dim, out_dim)
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, feat0: torch.Tensor, feat1: torch.Tensor) -> torch.Tensor:
        # feat0: [B, C, N]，feat1: [B, C, W, H]
        _, channels_pts, num_pts = feat0.size()
        batch_size, channels_img, width, height = feat1.size()
        assert channels_pts == channels_img, "feat0 与 feat1 的通道数不一致"

        # 点特征生成 query: [B, N, C_out]
        proj_query = self.query_conv(rearrange(feat0, "b c n -> b n c"))

        # 展平图像特征生成 key: [B, W*H, C_out]
        proj_key = self.key_conv(rearrange(feat1, "b c w h -> b (w h) c"))

        # 对空间位置的注意力 logits: [B, N, W*H]
        energy = torch.bmm(proj_query, rearrange(proj_key, "b wh c -> b c wh"))

        # 对每个点在空间维做 softmax，并按 sqrt(dim) 缩放
        attention = self.softmax(energy) / channels_pts ** 0.5

        # 图像特征生成 value: [B, W*H, C_out]
        proj_value = self.value_conv(rearrange(feat1, "b c w h -> b (w h) c"))

        # 聚合每个点的图像信息 -> [B, N, C_out]
        out = self.out_conv(torch.bmm(attention, proj_value))

        # 还原为 [B, C, N] 并做残差
        out = rearrange(out, "b n c -> b c n") + feat0
        return out


class SelfAttention(nn.Module):
    """
    图像特征图上的 2D 自注意力（类似 non-local block）。
GLobal_Token_seflAttention
    参数:
        in_dim: 输入通道数。
        out_dim: query/key 投影使用的通道数。
    """

    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.chanel_in = in_dim
        self.out_dim = out_dim

        self.query_conv = nn.Conv2d(in_dim, out_dim, kernel_size=1)
        self.key_conv = nn.Conv2d(in_dim, out_dim, kernel_size=1)
        self.value_conv = nn.Conv2d(in_dim, in_dim, kernel_size=1)
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x: torch.Tensor):
        """
        Args:
            x: 图像特征图，形状 [B, C, W, H]。
        Returns:
            (attention 输出, 注意力矩阵)
                - output: 与 x 同形状。
                - attention: [B, N, N]，其中 N = W * H。
        """
        batch_size, channels, width, height = x.size()

        # 展平空间维计算注意力矩阵
        proj_query = self.query_conv(x).view(batch_size, -1, width * height).permute(0, 2, 1)
        proj_key = self.key_conv(x).view(batch_size, -1, width * height)

        # 点积得到注意力 logits: [B, N, N]
        energy = torch.bmm(proj_query, proj_key)

        # 在第二个空间维做 softmax
        attention = self.softmax(energy)

        # value 保持完整通道深度以保留信息
        proj_value = self.value_conv(x).view(batch_size, -1, width * height)

        # 应用注意力并还原回特征图
        out = torch.bmm(proj_value, attention.permute(0, 2, 1))
        out = out.view(batch_size, channels, width, height)
        return out, attention


if __name__ == "__main__":
    # 简单冒烟测试，验证张量形状是否匹配
    x = torch.randn(size=(4, 16, 20, 20))
    self_atten_spatial = SelfAttention(16, 4)
    y = self_atten_spatial(x)
    print("y.size:", y[0].size())
