"""Predict cloud-to-camera poses and optionally score labeled frames."""
import argparse
from pathlib import Path

import cv2
import numpy as np
import torch
from scipy.spatial.transform import Rotation

from data.options import add_dataset_args, make_dataset, make_options
from model.kpconv.preprocess_data import unbatch_pyramid
from model.network import GAI2P


def get_P_diff(P_pred_np, P_gt_np):
    delta = np.linalg.inv(P_pred_np) @ P_gt_np
    translation = np.linalg.norm(delta[:3, 3])
    # Preserve the repository's Euler-angle metric for comparison.
    angles = Rotation.from_matrix(delta[:3, :3]).as_euler("xzy", degrees=True)
    return translation, np.abs(angles).sum()


def estimate_pose(points, pixels, K):
    if len(points) < 4:
        return None
    try:
        ok, rvec, tvec, inliers = cv2.solvePnPRansac(
            np.ascontiguousarray(points, dtype=np.float32),
            np.ascontiguousarray(pixels, dtype=np.float32),
            K, None, iterationsCount=10000,
        )
    except cv2.error:
        return None
    if not ok or inliers is None or len(inliers) < 4:
        return None
    pose = np.eye(4)
    pose[:3, :3] = cv2.Rodrigues(rvec)[0]
    pose[:3, 3] = tvec.ravel()
    return pose if np.isfinite(pose).all() else None


@torch.no_grad()
def predict(model, data):
    pyramid = unbatch_pyramid(data["pc_data_dict"], "cuda")
    # Test-time matches are computed without ground-truth keypoints or poses.
    outputs = model(pyramid, data["img"].cuda(), None, None, None, "test")
    _, _, _, scores, patches, descriptors, centers, points = outputs
    best = torch.cosine_similarity(patches, descriptors.unsqueeze(-1), dim=1).argmax(dim=1)
    pixels = (centers - 2 + torch.stack((best % 4, best // 4))).T.float().cpu().numpy()
    points = points.cpu().numpy()
    K = data["K"][0].numpy()
    pose = estimate_pose(points, pixels, K)
    return {
        "image": data.get("image_path", [None])[0],
        "cloud": data.get("cloud_path", [None])[0],
        "success": pose is not None,
        "pred_P": pose,
        "K": K,
        "points": pyramid["points"][1].cpu().numpy(),
        "superpoints": pyramid["points"][-1].cpu().numpy(),
        "superpoints_score": scores.cpu().numpy(),
        "fine_xy": pixels,
        "object_points": points,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ckpt", help="GAI2P checkpoint")
    add_dataset_args(parser)
    parser.add_argument("--split", choices=["val", "test"], default="val")
    parser.add_argument("--eval_path", "--eval-path", default="eval_results")
    args = parser.parse_args()
    opt = make_options(args)
    dataset = make_dataset(opt, args.split, inference=True)
    loader = torch.utils.data.DataLoader(dataset, batch_size=1, shuffle=False,
                                        num_workers=opt.num_workers)
    model = GAI2P(opt)
    model.load_state_dict(torch.load(args.ckpt, map_location="cpu", weights_only=True))
    model.cuda().eval()

    output = Path(args.eval_path) / args.dataset / args.split
    output.mkdir(parents=True, exist_ok=True)
    errors = []
    success = 0
    for step, data in enumerate(loader):
        result = predict(model, data)
        success += int(result["success"])
        if "P" in data:
            result["GT_P"] = result["P"] = data["P"][0].numpy()
            # Failed registrations remain in the recall denominator.
            errors.append(get_P_diff(result["pred_P"], result["GT_P"])
                          if result["success"] else (np.inf, np.inf))
        np.save(output / f"{step:06d}.npy", result)
        print(step, "OK" if result["success"] else "PnP failed", result["image"])
    print(f"Estimated poses: {success}/{len(dataset)}. Results in {output}")
    t_error, r_error = np.asarray(errors, dtype=float).reshape(-1, 2).T
    np.savez(output / "metrics.npz", t_error=t_error, r_error=r_error, frames=len(dataset))


if __name__ == "__main__":
    main()
