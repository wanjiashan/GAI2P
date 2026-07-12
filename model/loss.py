# loss.py
import torch
import torch.nn as nn
import torch.nn.functional as F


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
