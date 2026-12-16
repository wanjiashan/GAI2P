"""Index synchronized camera/LiDAR runs without copying the source data."""
import argparse
import ast
import json
from pathlib import Path

import numpy as np

from .options import DATASETS, dataset_name


IMAGES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
CLOUDS = {".txt", ".xyz", ".npy", ".bin", ".pcd", ".ply", ".csv"}


def uav_calibrations(path):
    # Only read the literal dictionaries and their scene mapping. Do not execute
    # Python from the dataset directory.
    tables = {}
    for node in ast.parse(path.read_text(encoding="utf-8-sig")).body:
        if not isinstance(node, ast.Assign) or not isinstance(node.targets[0], ast.Name):
            continue
        name = node.targets[0].id
        if name == "scenename_to_calibration":
            return {ast.literal_eval(k): tables[v.id]
                    for k, v in zip(node.value.keys, node.value.values)}
        if name.endswith("_calibration"):
            tables[name] = ast.literal_eval(node.value)
    raise ValueError(f"{path}: missing scenename_to_calibration")


def index_files(paths):
    files = {}
    for path in paths:
        if path.stem in files:
            raise ValueError(f"Ambiguous frame {path} and {files[path.stem]}")
        files[path.stem] = path
    if not files:
        raise ValueError("No frames found. Check the sequence name and directory layout.")
    return files


def frame_pairs(images, clouds, pairs):
    if pairs.is_file():
        for line in pairs.read_text(encoding="utf-8-sig").splitlines():
            fields = line.partition("#")[0].split()
            if not fields:
                continue
            if len(fields) not in (1, 2):
                raise ValueError(f"{pairs}: expected image and LiDAR frame IDs, got {line}")
            image, cloud = (Path(f.replace("\\", "/")).name for f in (fields[0], fields[-1]))
            # A bare timestamp such as 1680000000.123 is already a frame ID.
            if image not in images:
                image = Path(image).stem
            if cloud not in clouds:
                cloud = Path(cloud).stem
            if image not in images or cloud not in clouds:
                raise ValueError(f"{pairs}: missing file for {line}")
            yield images[image], clouds[cloud]
    else:
        if images.keys() != clouds.keys():
            raise ValueError(f"Frame IDs differ. Provide explicit image/cloud pairs in {pairs}")
        for key in sorted(images):
            yield images[key], clouds[key]


def uav_run(root, run, calibrations):
    # Support both run/CAM + run/LIDAR and CAM/run + LIDAR/run.
    folders = [p for p in root.rglob(run) if p.is_dir() and p.name == run]
    frames = [p for folder in folders for p in folder.rglob("*") if p.is_file()
              and not any("label" in d.lower() for d in p.relative_to(root).parts[:-1])]
    images = index_files(p for p in frames if p.suffix.lower() in IMAGES)
    clouds = index_files(p for p in frames if p.suffix.lower() in CLOUDS
                         and any("lidar" in d.lower() and "cam" not in d.lower()
                                 for d in p.relative_to(root).parts[:-1])
                         and p.name != "pairs.txt")
    cal = calibrations[run]
    pose = np.eye(4)
    pose[:3, :3] = np.reshape(cal["camera_ext_R"], (3, 3))
    pose[:3, 3] = np.reshape(cal["camera_ext_t"], 3)
    K = np.reshape(cal["camera_intrinsic"], (3, 3))
    pairs = next((d / "pairs.txt" for d in folders if (d / "pairs.txt").is_file()),
                 root / run / "pairs.txt")
    for image, cloud in frame_pairs(images, clouds, pairs):
        yield image, cloud, K, pose, cal["camera_dist_coeffs"]


def hfut_run(root, run):
    folder = root / run
    calib = folder / "calib"
    images = index_files(p for p in (folder / "cam").iterdir() if p.suffix.lower() in IMAGES)
    clouds = index_files(p for p in (folder / "lidar").iterdir() if p.suffix.lower() in CLOUDS)
    pairs = list(frame_pairs(images, clouds, folder / "pairs.txt"))
    K = np.loadtxt(calib / "K.txt").reshape(3, 3)
    dist_file = calib / "dist.txt"
    dist = np.loadtxt(dist_file).ravel().tolist() if dist_file.exists() else []
    poses = [None]
    if (calib / "T_gt.txt").is_file():
        poses = np.loadtxt(calib / "T_gt.txt").reshape(-1, 4, 4)
        if len(poses) not in (1, len(pairs)):
            raise ValueError(f"{folder}: expected a shared pose or one pose per pair")
    for i, (image, cloud) in enumerate(pairs):
        yield image, cloud, K, poses[0 if len(poses) == 1 else i], dist


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=dataset_name, choices=["uavscenes", "hfut_op360"])
    parser.add_argument("split", choices=["train", "val", "test"])
    parser.add_argument("runs", nargs="+", help="Sequence names for this split")
    parser.add_argument("--data-path", type=Path)
    parser.add_argument("--calibration", type=Path, help="UAVScenes calibration_results.py")
    parser.add_argument("--rectified", action="store_true", help="Images are already undistorted")
    args = parser.parse_args()
    root = args.data_path or Path(DATASETS[args.dataset]().data_path)
    if args.dataset == "uavscenes":
        tables = uav_calibrations(args.calibration or root / "calibration_results.py")
    rows = []
    for run in args.runs:
        frames = (uav_run(root, run, tables) if args.dataset == "uavscenes"
                  else hfut_run(root, run))
        count = len(rows)
        for image, cloud, K, pose, dist in frames:
            row = dict(image=image.relative_to(root).as_posix(),
                       cloud=cloud.relative_to(root).as_posix(), K=K.tolist())
            if pose is not None:
                row["P"] = pose.tolist()
            elif args.split != "test":
                raise ValueError(f"Missing calib/T_gt.txt for {run}")
            if dist and not args.rectified:
                row["dist"] = dist
            rows.append(json.dumps(row, ensure_ascii=False))
        if len(rows) == count:
            raise ValueError(f"No pairs in {run}")
    output = root / f"{args.split}.jsonl"
    output.write_text("\n".join(rows) + "\n", encoding="utf-8")
    print(f"Wrote {len(rows)} pairs to {output}")


if __name__ == "__main__":
    main()
