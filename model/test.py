import traceback
import inspect
import re
import torch
import torch.nn as nn

try:
    from .model import GAI2P
    from .fusion_model import OverlapEstimator, VertexPred
    from .kpconv.modules import get_norm
except ImportError:
    from model import GAI2P
    from fusion_model import OverlapEstimator, VertexPred
    from kpconv.modules import get_norm


def pick_supported_norm(get_norm_fn):
    try:
        src = inspect.getsource(get_norm_fn)
        cands = set(re.findall(r"norm\s*==\s*['\"]([^'\"]+)['\"]", src))
        for m in re.findall(r"norm\s*in\s*\[([^\]]+)\]", src):
            for s in re.findall(r"['\"]([^'\"]+)['\"]", m):
                cands.add(s)
        for p in ["bn", "gn", "ln"]:
            if p in cands:
                return p
    except Exception:
        pass

    for p in ["bn", "gn", "ln"]:
        try:
            _ = get_norm_fn(p, 64, 32)
            return p
        except Exception:
            continue
    return "bn"


class DummyOpt:
    def __init__(self):
        self.img_H = 160
        self.img_W = 512
        self.img_fine_resolution_scale = 2
        self.norm = pick_supported_norm(get_norm)


def _make_neighbors(N: int, K: int, device):
    if N <= 0:
        return torch.empty((0, K), dtype=torch.long, device=device)
    base = torch.arange(N, device=device, dtype=torch.long).view(N, 1).repeat(1, K)
    if K > 1:
        jitter = torch.randint(0, N, (N, K), device=device, dtype=torch.long)
        mask = (torch.rand((N, K), device=device) > 0.7)
        base = torch.where(mask, jitter, base)
    return base


def _make_subsampling(N_prev: int, N_next: int, K: int, device):
    if N_next <= 0:
        return torch.empty((0, K), dtype=torch.long, device=device)
    if N_prev <= 0:
        return torch.zeros((N_next, K), dtype=torch.long, device=device)
    return torch.randint(0, N_prev, (N_next, K), device=device, dtype=torch.long)


def _make_upsampling(N_prev: int, N_next: int, device):
    if N_prev <= 0:
        return torch.empty((0, 1), dtype=torch.long, device=device)
    if N_next <= 0:
        return torch.zeros((N_prev, 1), dtype=torch.long, device=device)
    return torch.randint(0, N_next, (N_prev, 1), device=device, dtype=torch.long)


def make_random_inputs(
    B=2,
    img_H=160,
    img_W=512,
    # ✅ 5层 points：0..4（最后一层=2560，和 KPConvFPN 最后特征对齐）
    N0=40960,
    N1=20480,
    N2=10240,
    N3=5120,
    N4=2560,  # points[-1]
    K=15,
    device="cuda" if torch.cuda.is_available() else "cpu",
):
    img = torch.randn(B, 3, img_H, img_W, device=device)

    pts0 = torch.randn(N0, 3, device=device)
    pts1 = torch.randn(N1, 3, device=device)
    pts2 = torch.randn(N2, 3, device=device)
    pts3 = torch.randn(N3, 3, device=device)
    pts4 = torch.randn(N4, 3, device=device)
    points = [pts0, pts1, pts2, pts3, pts4]

    intensity = torch.randn(N0, 1, device=device) * 0.01
    feats = torch.cat([pts0, intensity], dim=1).contiguous()  # [N0,4]

    def split_lengths(total, B):
        base = total // B
        lens = [base] * (B - 1)
        lens.append(total - base * (B - 1))
        return torch.tensor(lens, device=device, dtype=torch.long)

    lengths = [split_lengths(N0, B), split_lengths(N1, B), split_lengths(N2, B),
               split_lengths(N3, B), split_lengths(N4, B)]

    neighbors = [
        _make_neighbors(N0, K, device),
        _make_neighbors(N1, K, device),
        _make_neighbors(N2, K, device),
        _make_neighbors(N3, K, device),
        _make_neighbors(N4, K, device),
    ]

    # subsampling: 0->1, 1->2, 2->3, 3->4（长度=4，subsamping_list[3] 存在）
    subsampling = [
        _make_subsampling(N0, N1, K, device),
        _make_subsampling(N1, N2, K, device),
        _make_subsampling(N2, N3, K, device),
        _make_subsampling(N3, N4, K, device),
    ]

    # upsampling: 反向映射（长度=4）
    upsampling = [
        _make_upsampling(N0, N1, device),
        _make_upsampling(N1, N2, device),
        _make_upsampling(N2, N3, device),
        _make_upsampling(N3, N4, device),
    ]

    pc_data_dict = {
        "feats": feats,
        "points": points,
        "neighbors": neighbors,
        "subsampling": subsampling,
        "upsampling": upsampling,
        "lengths": lengths,
    }

    fine_center_kpt_coors = None
    fine_xy = None
    fine_pc_inline_index = None
    mode = "test"
    return pc_data_dict, img, fine_center_kpt_coors, fine_xy, fine_pc_inline_index, mode


class FusionOnlyToy(nn.Module):
    def __init__(self):
        super().__init__()
        self.overlap = OverlapEstimator()
        self.vertex = VertexPred()

    def forward(self, pcd_feats_1024, global_img_feats_512, pcd_points_3, pcd_lengths):
        overlap_logits = self.overlap(
            pcd_feats=pcd_feats_1024,
            global_img_feats=global_img_feats_512,
            pcd_points_c=pcd_points_3,
            pcd_lengths=pcd_lengths
        )
        overlap_prob = torch.sigmoid(overlap_logits)
        vertex = self.vertex(
            pcd_masks=overlap_prob,
            pcd_tokens=global_img_feats_512,
            pcd_feats=pcd_feats_1024,
            pcd_points=pcd_points_3,
            pcd_lengths=pcd_lengths
        )
        return overlap_logits, vertex


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    opt = DummyOpt()
    print(f"[Info] device={device}, opt.norm={opt.norm}")

    pc_data_dict, img, fine_center_kpt_coors, fine_xy, fine_pc_inline_index, mode = make_random_inputs(
        B=1, img_H=opt.img_H, img_W=opt.img_W, device=device
    )

    print("=== Try running real GAI2P forward ===")
    try:
        model = GAI2P(opt).to(device)
        model.eval()
        with torch.no_grad():
            outs = model(
                pc_data_dict,
                img,
                fine_center_kpt_coors,
                fine_xy,
                fine_pc_inline_index,
                mode
            )

        print("Real GAI2P forward SUCCESS.")
        print("Returned items:", len(outs))
        for i, x in enumerate(outs):
            if x is None:
                print(f"  out[{i}]: None")
            elif torch.is_tensor(x):
                print(f"  out[{i}]: shape={tuple(x.shape)} dtype={x.dtype} device={x.device}")
            else:
                print(f"  out[{i}]: type={type(x)}")
        return

    except Exception as e:
        print("Real GAI2P forward FAILED.")
        print("Error:", repr(e))
        traceback.print_exc()

    print("\n=== Fallback: running FusionOnlyToy (fusion heads only) ===")
    B = img.shape[0]
    sumNi = pc_data_dict["points"][-1].shape[0]  # 这里用最后一层更一致
    pcd_feats_1024 = torch.randn(sumNi, 1024, device=device)
    global_img_feats_512 = torch.randn(B, 512, device=device)
    pcd_points_3 = pc_data_dict["points"][-1]
    pcd_lengths = pc_data_dict["lengths"][-1]

    toy = FusionOnlyToy().to(device).eval()
    with torch.no_grad():
        overlap_logits, vertex = toy(pcd_feats_1024, global_img_feats_512, pcd_points_3, pcd_lengths)

    print("FusionOnlyToy SUCCESS.")
    print("overlap_logits:", tuple(overlap_logits.shape))
    print("vertex:", tuple(vertex.shape))


if __name__ == "__main__":
    main()
