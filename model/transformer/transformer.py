import copy
import torch
import torch.nn as nn
import torch.nn.functional as F
from .linear_attention import LinearAttention, FullAttention


# D_MODEL = 128
# D_FFN = 256
# NHEAD = 4
# LAYER_NAMES = ['self', 'cross'] * 4
# ATTENTION = 'full'  # options: ['linear', 'full']


class LoFTREncoderLayer(nn.Module):
    def __init__(self,
                 d_model,
                 nhead,
                 attention='full'):
        super(LoFTREncoderLayer, self).__init__()

        self.dim = d_model // nhead
        self.nhead = nhead

        # multi-head attention
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.attention = LinearAttention() if attention == 'linear' else FullAttention()
        self.merge = nn.Linear(d_model, d_model, bias=False)

        # feed-forward network
        self.mlp = nn.Sequential(
            nn.Linear(d_model*2, d_model*2, bias=False),
            nn.ReLU(True),
            nn.Linear(d_model*2, d_model, bias=False),
        )

        # norm and dropout
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

    def _attention_with_bias(self, queries, keys, values, attn_bias):
        """Full attention with an additive geometry prior on the logits."""
        if not isinstance(self.attention, FullAttention):
            raise ValueError("Geometry-aware cross-attention requires ATTENTION='full'.")

        logits = torch.einsum("nlhd,nshd->nlsh", queries, keys)
        logits = logits / queries.size(3) ** 0.5

        if attn_bias.dim() == 3:
            attn_bias = attn_bias.unsqueeze(-1)
        elif attn_bias.dim() != 4:
            raise ValueError(f"attn_bias must be [B,L,S] or [B,L,S,H], got {attn_bias.shape}")

        logits = logits + attn_bias.to(device=logits.device, dtype=logits.dtype)
        attention = torch.softmax(logits, dim=2)
        if self.attention.use_dropout:
            attention = self.attention.dropout(attention)

        return torch.einsum("nlsh,nshd->nlhd", attention, values).contiguous()

    def forward(self, x, source, attn_bias=None):
        """
        Args:
            x (torch.Tensor): [N, L, C]
            source (torch.Tensor): [N, S, C]
            attn_bias (torch.Tensor, optional): [N, L, S] additive logits bias.
        """
        bs = x.size(0)  # batch size
        query, key, value = x, source, source

        # multi-head attention
        query = F.normalize(self.q_proj(query).view(bs, -1, self.nhead, self.dim))  # [N, L, (H, D)]
        key = self.k_proj(key).view(bs, -1, self.nhead, self.dim)  # [N, S, (H, D)]
        value = self.v_proj(value).view(bs, -1, self.nhead, self.dim)
        if attn_bias is None:
            message = self.attention(query, key, value)  # [N, L, (H, D)]
        else:
            message = self._attention_with_bias(query, key, value, attn_bias)
        message = self.merge(message.view(bs, -1, self.nhead*self.dim))  # [N, L, C]
        message = self.norm1(message)

        # feed-forward network
        message = self.mlp(torch.cat([x, message], dim=2))
        message = self.norm2(message)

        return x + message


class LocalFeatureTransformer(nn.Module):
    """A Local Feature Transformer (LoFTR) module."""

    def __init__(self, D_MODEL, NHEAD, LAYER_NAMES, ATTENTION):
        super(LocalFeatureTransformer, self).__init__()

        self.d_model = D_MODEL
        self.nhead = NHEAD
        self.layer_names = LAYER_NAMES
        encoder_layer = LoFTREncoderLayer(D_MODEL, NHEAD, ATTENTION)
        self.layers = nn.ModuleList([copy.deepcopy(encoder_layer) for _ in range(len(self.layer_names))])
        self._reset_parameters()

    def _reset_parameters(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    @staticmethod
    def _batch_tensor(x, batch_size, device, dtype, name):
        x = x.to(device=device, dtype=dtype)
        if x.dim() == 2:
            x = x.unsqueeze(0)
        if x.size(0) == 1 and batch_size > 1:
            x = x.expand(batch_size, *x.shape[1:])
        if x.size(0) != batch_size:
            raise ValueError(f"{name} batch size {x.size(0)} does not match feature batch {batch_size}")
        return x

    @staticmethod
    def _batch_pose(T0, batch_size, device, dtype):
        T0 = T0.to(device=device, dtype=dtype)
        if T0.dim() == 2:
            T0 = T0.unsqueeze(0)
        if T0.size(0) == 1 and batch_size > 1:
            T0 = T0.expand(batch_size, *T0.shape[1:])
        if T0.size(0) != batch_size:
            raise ValueError(f"T0 batch size {T0.size(0)} does not match feature batch {batch_size}")
        if T0.shape[-2:] == (4, 4):
            T0 = T0[:, :3, :]
        if T0.shape[-2:] != (3, 4):
            raise ValueError(f"T0 must be [3,4], [4,4], [B,3,4], or [B,4,4], got {T0.shape}")
        return T0

    @staticmethod
    def build_geometric_prior(
        img_coords,
        pcd_coords,
        K,
        T0,
        feature_hw=None,
        sigma_p=4.0,
        delta_u=0.0,
        delta_v=0.0,
        z_min=1e-6,
        gamma_g=1.0,
        mask_value=None,
        device=None,
        dtype=None,
    ):
        """
        Build the GACA additive prior G_{I<-P}.

        Args:
            img_coords: [B,L,2] or [L,2], image token centers in feature-map coordinates.
            pcd_coords: [B,S,3] or [S,3], point/superpoint centers.
            K: [B,3,3] or [3,3], intrinsic matrix in the same image scale as img_coords.
            T0: [B,3,4]/[B,4,4] or [3,4]/[4,4], coarse point-to-camera pose.
            feature_hw: (H, W). If omitted, it is inferred from img_coords.
            sigma_p: spatial decay scale for the projection-consistency bias.
            delta_u/delta_v: buffered FOV margins in feature-map coordinates.
            z_min: minimum valid camera-frame depth.
            gamma_g: geometry prior strength.
            mask_value: value for invalid FOV candidates. Defaults to a large negative value.

        Returns:
            Tensor [B,L,S], ready to add to image-to-point attention logits.
        """
        if device is None:
            device = img_coords.device
        if dtype is None:
            dtype = img_coords.dtype if torch.is_floating_point(img_coords) else torch.float32

        batch_candidates = []
        for tensor in (img_coords, pcd_coords, K, T0):
            if tensor.dim() == 3:
                batch_candidates.append(tensor.size(0))
        batch_size = max(batch_candidates) if batch_candidates else 1
        img_coords = LocalFeatureTransformer._batch_tensor(img_coords, batch_size, device, dtype, "img_coords")
        pcd_coords = LocalFeatureTransformer._batch_tensor(pcd_coords, batch_size, device, dtype, "pcd_coords")
        K = LocalFeatureTransformer._batch_tensor(K, batch_size, device, dtype, "K")
        T0 = LocalFeatureTransformer._batch_pose(T0, batch_size, device, dtype)

        if feature_hw is None:
            max_xy = img_coords.detach().amax(dim=1)
            height = int(max_xy[:, 1].max().item()) + 1
            width = int(max_xy[:, 0].max().item()) + 1
        else:
            height, width = int(feature_hw[0]), int(feature_hw[1])

        rotation = T0[:, :, :3]
        translation = T0[:, :, 3]
        cam_points = torch.matmul(pcd_coords, rotation.transpose(1, 2)) + translation.unsqueeze(1)
        depth = cam_points[..., 2]

        projected = torch.matmul(cam_points, K.transpose(1, 2))
        uv = projected[..., :2] / projected[..., 2:].clamp_min(1e-6)

        dist_sq = torch.sum((img_coords.unsqueeze(2) - uv.unsqueeze(1)) ** 2, dim=-1)
        sigma_p = max(float(sigma_p), 1e-6)
        prior = -dist_sq / (2.0 * sigma_p * sigma_p)

        valid = (
            (uv[..., 0] >= -float(delta_u)) &
            (uv[..., 0] <= width + float(delta_u)) &
            (uv[..., 1] >= -float(delta_v)) &
            (uv[..., 1] <= height + float(delta_v)) &
            (depth > float(z_min))
        )

        if mask_value is None:
            mask_value = -1e4 if dtype in (torch.float16, torch.bfloat16) else -1e9
        prior = prior.masked_fill(~valid.unsqueeze(1), float(mask_value))
        return prior * float(gamma_g)

    def forward(self, feat0, feat1, geo_prior=None, geometry=None):
        """
        Args:
            feat0 (torch.Tensor): [N, L, C]
            feat1 (torch.Tensor): [N, S, C]
            geo_prior (torch.Tensor, optional): [N,L,S] GACA prior for feat0 <- feat1.
            geometry (dict, optional): Inputs for build_geometric_prior().
        """

        assert self.d_model == feat0.size(2), "the feature number of src and transformer must be equal"
        if geometry is not None:
            if geo_prior is not None:
                raise ValueError("Pass either geo_prior or geometry, not both.")
            geo_prior = self.build_geometric_prior(
                device=feat0.device,
                dtype=feat0.dtype,
                **geometry,
            )

        for layer, name in zip(self.layers, self.layer_names):
            if name == 'self':
                feat0 = layer(feat0, feat0)
                feat1 = layer(feat1, feat1)
            elif name == 'cross':
                feat0 = layer(feat0, feat1, attn_bias=geo_prior)
                reverse_prior = geo_prior.transpose(1, 2) if geo_prior is not None else None
                feat1 = layer(feat1, feat0, attn_bias=reverse_prior)
            else:
                raise KeyError

        return feat0, feat1
