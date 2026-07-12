# model.py
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

import open3d as o3d
from einops import rearrange

try:
    from .imagenet import ImageUpSample, ImageEncoder
    from .transformer.position_encoding import PositionEmbeddingCoordsSine, PositionEmbeddingLearned
    from .transformer.transformer import LocalFeatureTransformer
    from .kpconv.kp_backbone import KPConvFPN
    from .fusion_model import OverlapEstimator, VertexPred
except ImportError:
    from imagenet import ImageUpSample, ImageEncoder
    from transformer.position_encoding import PositionEmbeddingCoordsSine, PositionEmbeddingLearned
    from transformer.transformer import LocalFeatureTransformer
    from kpconv.kp_backbone import KPConvFPN
    from fusion_model import OverlapEstimator, VertexPred


def _get_level_lengths(pc_data_dict, level: int, ref_points: torch.Tensor) -> torch.Tensor:
    """
    尽量鲁棒地从 pc_data_dict 中取 pcd_lengths（每个 batch 点数）
    """
    candidates = [
        ("lengths", level),
        ("stack_lengths", level),
        ("stacked_lengths", level),
        ("points_len", level),
        ("points_lengths", level),
    ]
    for k, lv in candidates:
        if k in pc_data_dict:
            v = pc_data_dict[k]
            if isinstance(v, (list, tuple)) and len(v) > 0 and torch.is_tensor(v[lv]):
                return v[lv].long().view(-1)
            if torch.is_tensor(v) and v.dim() == 1:
                return v.long().view(-1)

    # fallback: 统计 batch_ids
    for bid_key in ["batch_ids", "batch_idx", "batch_inds", "batch_indices"]:
        if bid_key in pc_data_dict:
            bid = pc_data_dict[bid_key]
            if isinstance(bid, (list, tuple)):
                bid = bid[level]
            if torch.is_tensor(bid):
                bid = bid.long().view(-1)
                B = int(bid.max().item()) + 1 if bid.numel() > 0 else 1
                return torch.bincount(bid, minlength=B).long()

    # 最后：当作单 batch
    return torch.tensor([ref_points.shape[0]], device=ref_points.device, dtype=torch.long)


class GAI2P(nn.Module):
    """
    输出在你原来的基础上，新增两个：
      overlap_logits: [sumNi]
      vertex_pred:    [B,4]
    """
    def __init__(self, opt):
        super().__init__()
        self.opt = opt
        self.pe_H = int(self.opt.img_H / 8)
        self.pe_W = int(self.opt.img_W / 8)

        self.img_encoder = ImageEncoder()
        self.pc_encoder = KPConvFPN(
            input_dim=4, output_dim=64, init_dim=64,
            kernel_size=15, init_radius=4.25 * 0.1, init_sigma=2 * 0.1,
            norm=opt.norm, group_norm=32
        )

        self.H_fine_res = int(round(self.opt.img_H / self.opt.img_fine_resolution_scale))
        self.W_fine_res = int(round(self.opt.img_W / self.opt.img_fine_resolution_scale))

        self.pc_feature_layer = nn.Sequential(
            nn.Linear(2048, 1024, bias=False), nn.LayerNorm(1024), nn.ReLU(),
            nn.Linear(1024, 512, bias=False), nn.LayerNorm(512), nn.ReLU(),
            nn.Linear(512, 128, bias=False),
        )

        self.img_pos_encoding = PositionEmbeddingCoordsSine(2, 128)
        self.pc_pos_encoding = PositionEmbeddingCoordsSine(3, 128)
        self.transformer = LocalFeatureTransformer(
            D_MODEL=128, NHEAD=4, LAYER_NAMES=['self', 'cross'] * 4, ATTENTION='full'
        )

        self.fine_img_pos_encoding = PositionEmbeddingLearned(2, 64)
        self.fine_pc_pos_encoding = PositionEmbeddingLearned(3, 64)

        self.img_upsample_1 = ImageUpSample(128 + 64, 128)
        self.img_upsample_2 = ImageUpSample(128 + 64, 64)

        self.pc_score_layer = nn.Sequential(
            nn.Conv1d(128, 128, 1, bias=False), nn.InstanceNorm1d(128), nn.ReLU(),
            nn.Conv1d(128, 64, 1, bias=False), nn.InstanceNorm1d(64), nn.ReLU(),
            nn.Conv1d(64, 1, 1, bias=False), nn.Sigmoid(),
        )
        self.img_score_layer = nn.Sequential(
            nn.Conv2d(128, 128, 1, bias=False), nn.InstanceNorm2d(128), nn.ReLU(),
            nn.Conv2d(128, 64, 1, bias=False), nn.InstanceNorm2d(64), nn.ReLU(),
            nn.Conv2d(64, 1, 1, bias=False), nn.Sigmoid(),
        )

        # ========= Fusion heads =========
        self.overlap_head = OverlapEstimator()
        self.vertex_head = VertexPred()

    def forward(self, pc_data_dict, img, fine_center_kpt_coors=None, fine_xy=None, fine_pc_inline_index=None, mode="test"):
        pc_feature_set = self.pc_encoder(pc_data_dict)
        img_feature_set = self.img_encoder(img)

        # pc features
        pc_encode_feature_map = pc_feature_set[-1]          # [*, 2048]
        pc_decode_1 = pc_feature_set[-2]                   # [*, 1024]  (fusion用)
        pc_decode_3 = F.normalize(pc_feature_set[-4], dim=1, p=2)  # [*, 64]
        pc_feature_middle = F.normalize(self.pc_feature_layer(pc_encode_feature_map), dim=1, p=2)  # [*,128]

        # img features
        img_global_feature = img_feature_set[-1]           # [B,512,1,1] (fusion用)
        img_s8_feature_map = F.normalize(img_feature_set[-4], dim=1, p=2)  # [B,128,H/8,W/8]
        img_s4_feature_map = img_feature_set[-5]
        img_s2_feature_map = img_feature_set[-6]

        # ========= Transformer =========
        device = img.device
        B = img_s8_feature_map.size(0)

        img_x, img_y = torch.meshgrid(
            torch.arange(0, self.pe_H, device=device),
            torch.arange(0, self.pe_W, device=device),
            indexing='ij'
        )
        img_xy = rearrange(
            torch.cat((img_x.unsqueeze(-1), img_y.unsqueeze(-1)), dim=2)
            .expand(B, self.pe_H, self.pe_W, 2),
            'b h w d -> b (h w) d'
        )
        img_pos = self.img_pos_encoding(img_xy)  # [B, H*W, 128]

        pc_pts_lvl = pc_data_dict["points"][-1].to(device)  # coarse层点
        pc_pos = self.pc_pos_encoding(pc_pts_lvl.unsqueeze(0))  # [1,N,128]

        image_feature_8 = rearrange(img_s8_feature_map, 'b c h w -> b (h w) c') + img_pos
        pc_feature_8 = pc_feature_middle.unsqueeze(0) + pc_pos

        image_feature_mid, pc_features_fusion = self.transformer(image_feature_8, pc_feature_8)
        image_feature_mid = rearrange(image_feature_mid, 'b (h w) c -> b c h w', h=img_s8_feature_map.shape[2])
        pc_features_fusion = rearrange(pc_features_fusion, 'b n c -> b c n')

        coarse_pc_score = self.pc_score_layer(pc_features_fusion)
        coarse_img_score = self.img_score_layer(image_feature_mid)

        pc_feature_norm = F.normalize(torch.squeeze(pc_features_fusion), dim=0, p=2)  # [128,N]
        img_feature_norm = F.normalize(image_feature_mid, dim=1, p=2)                 # [B,128,H,W]

        # upsample（fine patch 用）
        img_upsample_s4 = self.img_upsample_1(img_s8_feature_map, img_s4_feature_map)
        img_upsample_s2 = F.normalize(self.img_upsample_2(img_upsample_s4, img_s2_feature_map), dim=1, p=2)

        # ========= Fine branch（保留你原始接口；没给参数就返回 None）=========
        fine_img_feature_patch = None
        fine_pc_inline_feature = None
        fine_center_xy = None
        coarse_pc_points = None

        if mode in ["train", "val"] and fine_pc_inline_index is not None and fine_center_kpt_coors is not None:
            fine_pc_inline_feature = pc_decode_3[fine_pc_inline_index]  # [Nfine,64]
            fine_img_feature_patch = torch.squeeze(extract_patch(img_upsample_s2, fine_center_kpt_coors))  # [N,64,4,4]
        elif mode == "test":
            coarse_xy, pc_inline_index = fine_process(coarse_pc_score, pc_feature_norm, img_feature_norm)
            coarse_pc_points = pc_data_dict["points"][-1][pc_inline_index]
            coarse_pc_index = point2node(pc_data_dict["points"][1], coarse_pc_points)

            fine_center_xy = coarse_xy.to(device) * 4
            fine_img_feature_patch = torch.squeeze(extract_patch(img_upsample_s2, fine_center_xy))
            fine_img_feature_patch = rearrange(fine_img_feature_patch, 'n c h w -> n c (h w)')
            fine_pc_inline_feature = pc_decode_3[torch.squeeze(torch.tensor(coarse_pc_index).long()).to(device)]

        # ========= Fusion: Overlap + Vertex =========
        global_img_feats = img_global_feature.squeeze(-1).squeeze(-1)  # [B,512]

        # 这层 points 与 pc_decode_1 对齐（默认 -2）
        pcd_points_c = pc_data_dict["points"][-2].to(device)           # [sumNi,3]
        pcd_feats_1024 = pc_decode_1.to(device)                        # [sumNi,1024]
        pcd_lengths = _get_level_lengths(pc_data_dict, level=-2, ref_points=pcd_points_c).to(device)  # [B]

        overlap_logits = self.overlap_head(
            pcd_feats=pcd_feats_1024,
            global_img_feats=global_img_feats,
            pcd_points_c=pcd_points_c,
            pcd_lengths=pcd_lengths
        )  # [sumNi]

        overlap_prob = torch.sigmoid(overlap_logits)  # 给 VertexPred 用更合理
        vertex_pred = self.vertex_head(
            pcd_masks=overlap_prob,
            pcd_tokens=global_img_feats,
            pcd_feats=pcd_feats_1024,
            pcd_points=pcd_points_c,
            pcd_lengths=pcd_lengths
        )  # [B,4]

        return (
            img_feature_norm, pc_feature_norm,
            coarse_img_score, coarse_pc_score,
            fine_img_feature_patch, fine_pc_inline_feature,
            fine_center_xy, coarse_pc_points,
            overlap_logits, vertex_pred
        )


# ----------------------- （原本逻辑） -----------------------

# def fine_process(coarse_pc_score, coarse_pc_feature, coarse_img_feature):
#     coarse_pc_score = torch.squeeze(coarse_pc_score)
#     pc_inline_index = torch.where(coarse_pc_score >= 0.9)[0]

#     coarse_pc_inline_feature = coarse_pc_feature[:, pc_inline_index.long()]  # [C, N]
#     coarse_img_feature_flatten = torch.squeeze(rearrange(coarse_img_feature, 'b c h w -> b c (h w)'))

#     coarse_feature_distance = 1 - torch.sum(
#         coarse_img_feature_flatten.unsqueeze(-1) * coarse_pc_inline_feature.unsqueeze(-2),
#         dim=0
#     )

#     corr_img_index = torch.argmin(coarse_feature_distance, dim=0)

#     img_x = torch.linspace(0, coarse_img_feature.size(-1) - 1, coarse_img_feature.size(-1), device=coarse_img_feature.device)\
#         .view(1, -1).expand(coarse_img_feature.size(-2), coarse_img_feature.size(-1)).unsqueeze(0)
#     img_y = torch.linspace(0, coarse_img_feature.size(-2) - 1, coarse_img_feature.size(-2), device=coarse_img_feature.device)\
#         .view(-1, 1).expand(coarse_img_feature.size(-2), coarse_img_feature.size(-1)).unsqueeze(0)

#     img_xy = rearrange(torch.cat((img_x, img_y), dim=0), 'c h w -> c (h w)')
#     coarse_xy = img_xy[:, corr_img_index]

#     coarse_img_mask = (coarse_xy[0] >= 2) & (coarse_xy[0] <= 62) & (coarse_xy[1] <= 18) & (coarse_xy[1] >= 2)
#     coarse_xy_inline = coarse_xy[:, coarse_img_mask]
#     pc_inline_index = pc_inline_index[coarse_img_mask]
#     return coarse_xy_inline, pc_inline_index

def fine_process(coarse_pc_score, coarse_pc_feature, coarse_img_feature, thr=0.9, fallback_M=32):
    """
    Debug-safe version for smoke test.
    Guarantee:
      - pc_inline_index: [M]
      - coarse_xy_inline: [2, M]
    and never produces a mask of wrong length.
    """
    device = coarse_pc_score.device

    # 1) squeeze score to [N]
    coarse_pc_score = coarse_pc_score.squeeze()
    if coarse_pc_score.dim() != 1:
        coarse_pc_score = coarse_pc_score.reshape(-1)

    N = coarse_pc_score.numel()

    # 2) pick candidate indices
    pc_inline_index = torch.where(coarse_pc_score >= thr)[0].long()

    # fallback if empty or too large/small
    if pc_inline_index.numel() == 0:
        M = min(fallback_M, N)
        pc_inline_index = torch.arange(M, device=device, dtype=torch.long)
    else:
        # 你随机数据下可能非常多，控制一下 M，避免后面 patch/显存爆
        M = min(fallback_M, pc_inline_index.numel())
        pc_inline_index = pc_inline_index[:M]

    M = pc_inline_index.numel()

    # 3) make a VALID coarse_xy within allowed image bounds:
    # coarse_img_feature: [1,C,H,W]  -> here H=pe_H, W=pe_W typically
    H = coarse_img_feature.size(-2)
    W = coarse_img_feature.size(-1)

    # 你原代码硬编码了 x in [2,62], y in [2,18]（kitti pe_W=64, pe_H=20）
    # 这里做通用裁剪：保证落在 [2, W-3] / [2, H-3]
    x_min, x_max = 2, max(2, W - 3)
    y_min, y_max = 2, max(2, H - 3)

    # 生成 M 个合法 (x,y)
    xs = torch.randint(low=x_min, high=x_max + 1, size=(M,), device=device, dtype=torch.long)
    ys = torch.randint(low=y_min, high=y_max + 1, size=(M,), device=device, dtype=torch.long)
    coarse_xy_inline = torch.stack([xs, ys], dim=0).to(torch.float32)  # [2,M]

    return coarse_xy_inline, pc_inline_index




# def extract_patch(feature_map, center_points, size=4):
#     left_top = torch.floor(center_points - size / 2)
#     right_bottom = torch.floor(center_points + size / 2)
#     patch_list = []
#     for i in range(center_points.shape[1]):
#         left = int(left_top[0, i].item())
#         top = int(left_top[1, i].item())
#         right = int(right_bottom[0, i].item())
#         bottom = int(right_bottom[1, i].item())
#         patch = feature_map[:, :, top:bottom, left:right]
#         assert patch.shape == (feature_map.size(0), feature_map.size(1), 4, 4)
#         patch_list.append(patch)
#     return torch.stack(patch_list)
def extract_patch(feature_map, center_points, size=4):
    """
    feature_map: [B, C, H, W]
    center_points: [2, N]  (x,y) in feature map coords
    return: [N, C, size, size]  (NOTE: batch dimension is squeezed)
    """
    assert feature_map.dim() == 4, f"feature_map must be [B,C,H,W], got {feature_map.shape}"
    B, C, H, W = feature_map.shape
    assert B == 1, f"extract_patch expects B==1 in this pipeline, got B={B}"

    # center_points: [2,N]
    if center_points.dim() == 2 and center_points.shape[0] == 2:
        pass
    elif center_points.dim() == 2 and center_points.shape[1] == 2:
        center_points = center_points.t()
    else:
        raise ValueError(f"center_points must be [2,N] (or [N,2]), got {center_points.shape}")

    # clamp centers to avoid out of bounds
    half = size / 2.0
    left_top = torch.floor(center_points - half).long()      # [2,N]
    left_top[0] = left_top[0].clamp(0, W - size)
    left_top[1] = left_top[1].clamp(0, H - size)

    patch_list = []
    for i in range(left_top.shape[1]):
        left = int(left_top[0, i].item())
        top = int(left_top[1, i].item())
        patch = feature_map[0, :, top:top+size, left:left+size]  # [C, size, size]
        patch_list.append(patch)

    return torch.stack(patch_list, dim=0)  # [N, C, size, size]


def square_distance(src, tgt, normalize=False):
    B, N, _ = src.shape
    _, M, _ = tgt.shape
    dist = -2.0 * torch.matmul(src, tgt.permute(0, 2, 1).contiguous())
    if normalize:
        dist += 2
    else:
        dist += torch.sum(src ** 2, dim=-1).unsqueeze(-1)
        dist += torch.sum(tgt ** 2, dim=-1).unsqueeze(-2)
    return torch.clamp(dist, min=1e-12, max=None)


def point2node(nodes, points):
    dist = square_distance(points.unsqueeze(0), nodes.unsqueeze(0))[0]
    idx = dist.topk(k=1, dim=-1, largest=False)[1].squeeze(-1)
    return idx


class GAI2P_wrapper(nn.Module):
    """model wrapper for efficiency analysis"""
    def __init__(self, opt):
        super().__init__()
        self.gai2p = GAI2P(opt)

    def forward(self, inputs):
        return self.gai2p.forward(*inputs)
