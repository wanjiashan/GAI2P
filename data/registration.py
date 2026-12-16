"""Camera and LiDAR pairs for UAVScenes and HFUT-OP360."""
import json
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d
import torch
from scipy.spatial import cKDTree
from torch.utils.data import Dataset

from model.kpconv.preprocess_data import precompute_point_cloud_stack_mode


def load_cloud(path):
    suffix = path.suffix.lower()
    if suffix in {".ply", ".pcd"}:
        attrs = o3d.t.io.read_point_cloud(str(path)).point
        xyz = attrs.positions.numpy()
        intensity = next((attrs[name].numpy().reshape(-1, 1)
                          for name in ("intensity", "intensities", "reflectivity")
                          if name in attrs), np.ones((len(xyz), 1)))
        normals = attrs.normals.numpy() if "normals" in attrs else None
    else:
        if suffix == ".npy":
            points = np.load(path, allow_pickle=False)
            if points.ndim == 2 and points.shape[0] in (3, 4, 6, 7) and points.shape[1] > 7:
                points = points.T
        elif suffix == ".bin":
            points = np.fromfile(path, dtype="<f4").reshape(-1, 4)
        else:
            points = np.loadtxt(path, delimiter="," if suffix == ".csv" else None, ndmin=2)
        if points.ndim != 2 or points.shape[1] < 3:
            raise ValueError(f"{path}: expected one XYZ point per row")
        xyz = points[:, :3]
        intensity = points[:, 3:4] if points.shape[1] >= 4 else np.ones((len(xyz), 1))
        normals = points[:, 4:7] if points.shape[1] == 7 else None
    valid = np.isfinite(xyz).all(axis=1) & np.isfinite(intensity[:, 0])
    if normals is not None:
        valid &= np.isfinite(normals).all(axis=1)
        normals = normals[valid]
    if valid.sum() < 4:
        raise ValueError(f"{path}: fewer than four usable points")
    return xyz[valid], intensity[valid], normals


def point_pyramid(path, count, rng):
    xyz, intensity, normals = load_cloud(path)
    ids = rng.choice(len(xyz), min(len(xyz), count), replace=False)
    xyz, intensity = xyz[ids], intensity[ids]
    if normals is None:
        cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(xyz))
        cloud.estimate_normals(o3d.geometry.KDTreeSearchParamKNN(knn=min(30, len(xyz))))
        cloud.orient_normals_towards_camera_location(np.zeros(3))
        normals = np.asarray(cloud.normals)
    else:
        normals = normals[ids]
    if len(xyz) < count:
        ids = np.concatenate([np.arange(len(xyz)), rng.choice(len(xyz), count - len(xyz))])
        xyz, intensity, normals = xyz[ids], intensity[ids], normals[ids]
    pyramid = precompute_point_cloud_stack_mode(xyz.T, intensity.T, normals.T, count, 5, rng)
    feats = np.concatenate((intensity, normals), axis=1).astype(np.float32)
    pyramid["feats"] = torch.from_numpy(feats)
    return pyramid


def supervision(pyramid, K8, pose, opt, rng, path):
    height, width = opt.img_H // 8, opt.img_W // 8
    points = pyramid["points"][-1].numpy()
    camera = points @ pose[:3, :3].T + pose[:3, 3]
    uvz = camera @ K8.T
    uv = uvz[:, :2] / np.maximum(uvz[:, 2:], 1e-6)
    # Use the quantized fine pixel to select its 4x4 patch consistently at ties.
    fine_pixels = np.floor(uv * 4)
    cells = np.floor((fine_pixels + 2) / 4)
    visible = ((camera[:, 2] > 1e-6) & (cells >= 1).all(axis=1)
               & (cells[:, 0] < width) & (cells[:, 1] < height))
    inside, outside = np.flatnonzero(visible), np.flatnonzero(~visible)
    if not len(inside):
        raise ValueError(f"{path}: no projected keypoints. Check K, cloud units and cloud-to-camera P.")
    pos = rng.choice(inside, opt.num_kpt, replace=len(inside) < opt.num_kpt)
    # A narrow LiDAR field of view can fall entirely inside the image.
    neg = (rng.choice(outside, opt.num_kpt, replace=len(outside) < opt.num_kpt)
           if len(outside) else outside)
    mask = np.zeros((height, width), dtype=np.float32)
    x, y = cells[inside].astype(np.int64).T
    mask[y, x] = 1
    coarse = cells[pos].astype(np.int64).T
    fine = fine_pixels[pos].astype(np.int64).T
    _, fine_ids = cKDTree(pyramid["points"][1].numpy()).query(points[pos])
    return {
        "K_4": torch.from_numpy(K8),
        "coarse_img_mask": torch.from_numpy(mask),
        "pc_kpt_idx": torch.as_tensor(pos, dtype=torch.long),
        "pc_outline_idx": torch.as_tensor(neg, dtype=torch.long),
        "coarse_img_kpt_idx": torch.from_numpy(coarse[1] * width + coarse[0]),
        "fine_center_kpt_coors": torch.from_numpy(coarse * 4),
        "fine_xy_coors": torch.from_numpy(fine),
        "fine_img_kpt_index": torch.from_numpy(fine[1] * (width * 4) + fine[0]),
        "fine_pc_inline_index": torch.as_tensor(fine_ids, dtype=torch.long),
    }


class RegistrationDataset(Dataset):
    def __init__(self, opt, split, inference=False):
        self.opt = opt
        self.root = Path(opt.data_path)
        self.training = split == "train" and not inference
        self.inference = inference
        manifest = self.root / f"{split}.jsonl"
        with manifest.open(encoding="utf-8-sig") as f:
            self.rows = [json.loads(line) for line in f if line.strip()]
        if not self.rows:
            raise ValueError(f"{manifest}: empty split")
        if not inference and any("P" not in row for row in self.rows):
            raise ValueError(f"{manifest}: training and validation require cloud-to-camera P")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        opt = self.opt
        rng = np.random if self.training else np.random.default_rng(index)
        image_path = self.root / row["image"]
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            raise OSError(f"Cannot read {image_path}")
        h, w = image.shape[:2]
        K = np.asarray(row["K"], dtype=np.float32).reshape(3, 3)
        if row.get("dist"):
            image = cv2.undistort(image, K, np.asarray(row["dist"], dtype=np.float32))
        image = cv2.resize(image, (opt.img_W, opt.img_H), interpolation=cv2.INTER_AREA)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        K[0] *= opt.img_W / w
        K[1] *= opt.img_H / h
        K2, K8 = K.copy(), K.copy()
        K2[:2] /= 2
        K8[:2] /= 8
        cloud = self.root / row["cloud"]
        pyramid = point_pyramid(cloud, opt.num_pc, rng)
        data = {
            "image_path": row["image"], "cloud_path": row["cloud"],
            "img": torch.from_numpy(image).permute(2, 0, 1).float().div_(255),
            "pc_data_dict": pyramid, "K": torch.from_numpy(K2),
        }
        if "P" in row:
            pose = np.asarray(row["P"], dtype=np.float32).reshape(4, 4)
            data["P"] = torch.from_numpy(pose)
            if not self.inference:
                data.update(supervision(pyramid, K8, pose, opt, rng, cloud))
        return data
