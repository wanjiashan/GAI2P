# loss.py
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange


def fine_circle_loss(fine_img_feature, fine_pc_feature, relative_index, num_kpt=64):
    m = 0.2
    gamma = 5

    fine_img_feature_flatten = rearrange(fine_img_feature, "n c h w -> n c (h w)")
    fine_pc_feature = fine_pc_feature.unsqueeze(-1)
    dist = torch.cosine_similarity(
        fine_img_feature_flatten.unsqueeze(-1),
        fine_pc_feature.unsqueeze(-2),
    )

    device = fine_img_feature.device
    relative_index = relative_index.long().to(device)
    label = torch.zeros(num_kpt, 16, device=device)
    index = torch.arange(0, num_kpt, 1, device=device)
    true_index = torch.cat((index.unsqueeze(1), relative_index.unsqueeze(1)), 1)
    label[true_index[:, 0], true_index[:, 1]] = 1

    dist = torch.squeeze(dist)
    pos = label
    neg = 1 - label
    sp = dist * pos
    sn = dist * neg
    ap = torch.relu(-sp.detach() + pos + pos * m)
    an = torch.relu(sn.detach() + neg * m)
    delta_p = 1 - m
    delta_n = m

    logit_p = -ap * (sp - pos * delta_p) * gamma
    logit_n = an * (sn - neg * delta_n) * gamma
    loss_p = torch.sum(torch.exp(logit_p) * pos, dim=-1)
    loss_n = torch.sum(torch.exp(logit_n) * neg, dim=-1)
    return torch.mean(torch.log(1 + loss_n * loss_p))


def overlap_loss(inline_pc_score, outline_pc_score):
    bce_loss = nn.BCELoss()
    device = inline_pc_score.device
    pos_label = torch.ones(inline_pc_score.shape[0], device=device)
    neg_label = torch.zeros(outline_pc_score.shape[0], device=device)
    label = torch.cat((pos_label, neg_label), 0)
    score = torch.cat((inline_pc_score, outline_pc_score), 0)
    return bce_loss(score, label)


def desc_loss(img_features, pc_features, correspondence_mask, pos_margin=0.2, neg_margin=0.8):
    dist = 1 - torch.sum(img_features.unsqueeze(-1) * pc_features.unsqueeze(-2), dim=0)

    pos_mask = correspondence_mask > 0
    pos_dist = dist[pos_mask]
    pos_loss = torch.mean(torch.clamp(pos_dist - pos_margin, min=0))

    neg_mask = correspondence_mask == 0
    neg_dist = dist[neg_mask]
    # Repeated samples from a small projected region may have no negative pairs.
    neg_loss = torch.clamp(neg_margin - neg_dist, min=0).sum() / max(neg_dist.numel(), 1)

    loss = pos_loss + neg_loss
    return loss, dist


def feature_fusion_pose_loss(pose_pred, pose_gt):
    pred_rot = F.normalize(pose_pred[:, 0:2], dim=-1)
    gt_rot = F.normalize(pose_gt[:, 0:2], dim=-1)
    loss_rot = (1.0 - (pred_rot * gt_rot).sum(dim=-1).clamp(-1.0, 1.0)).mean()
    loss_trans = F.smooth_l1_loss(pose_pred[:, 2:4], pose_gt[:, 2:4])
    return loss_rot + loss_trans, loss_rot, loss_trans


class FusionLoss(nn.Module):
    """
    组合损失：
      - overlap: BCEWithLogits（输入 logits，更稳定）
      - vertex center: SmoothL1
      - vertex dir: 1 - cosine_similarity
    """
    def __init__(
        self,
        w_overlap: float = 1.0,
        w_center: float = 1.0,
        w_dir: float = 1.0,
        pos_weight: float | None = None,
    ):
        super().__init__()
        self.w_overlap = float(w_overlap)
        self.w_center = float(w_center)
        self.w_dir = float(w_dir)

        if pos_weight is not None:
            pw = torch.tensor([float(pos_weight)], dtype=torch.float32)
            self.bce = nn.BCEWithLogitsLoss(pos_weight=pw)
        else:
            self.bce = nn.BCEWithLogitsLoss()

        self.center_loss = nn.SmoothL1Loss()

    def forward(
        self,
        overlap_logits: torch.Tensor,  # [sumNi]
        vertex_pred: torch.Tensor,     # [B,4]
        overlap_gt: torch.Tensor | None = None,  # [sumNi]
        vertex_gt: torch.Tensor | None = None,   # [B,4]
    ) -> dict:
        losses = {}
        total = overlap_logits.new_tensor(0.0)

        # ---- overlap ----
        if overlap_gt is not None:
            overlap_gt_f = overlap_gt.float().view(-1).to(overlap_logits.device)
            overlap_logits_f = overlap_logits.view(-1)
            l_overlap = self.bce(overlap_logits_f, overlap_gt_f)
            losses["loss_overlap"] = l_overlap
            total = total + self.w_overlap * l_overlap

        # ---- vertex ----
        if vertex_gt is not None:
            vertex_gt = vertex_gt.to(vertex_pred.device).float()
            pred_center = vertex_pred[:, 0:2]
            pred_dir = vertex_pred[:, 2:4]
            gt_center = vertex_gt[:, 0:2]
            gt_dir = vertex_gt[:, 2:4]

            l_center = self.center_loss(pred_center, gt_center)
            losses["loss_center"] = l_center
            total = total + self.w_center * l_center

            # dir: cosine loss
            pred_dir_n = F.normalize(pred_dir, dim=-1)
            gt_dir_n = F.normalize(gt_dir, dim=-1)
            cos = (pred_dir_n * gt_dir_n).sum(dim=-1).clamp(-1.0, 1.0)
            l_dir = (1.0 - cos).mean()
            losses["loss_dir"] = l_dir
            total = total + self.w_dir * l_dir

        losses["loss_total"] = total
        return losses
