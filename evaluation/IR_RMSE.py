"""Compute reprojection errors at the fine matching resolution."""
import numpy as np

from .calc_result import result_path


def main():
    root = result_path()
    thresholds = np.arange(51) * 0.2
    ratios, rmse = [], []
    with np.load(root / "metrics.npz") as metrics:
        frames = int(metrics["frames"])
    for index in range(frames):
        result = np.load(root / f"{index:06d}.npy", allow_pickle=True).item()
        if "GT_P" not in result or not len(result["object_points"]):
            continue
        pose = result["GT_P"]
        camera = result["object_points"] @ pose[:3, :3].T + pose[:3, 3]
        projected = camera @ result["K"].T
        valid = projected[:, 2] > 1e-6
        residual = np.full(len(camera), np.inf)
        xy = projected[valid, :2] / projected[valid, 2:]
        residual[valid] = np.linalg.norm(result["fine_xy"][valid] - xy, axis=1)
        ratios.append((residual[:, None] <= thresholds).mean(axis=0))
        if valid.any():
            rmse.append(np.sqrt(np.mean(residual[valid] ** 2)))
    if not ratios:
        raise SystemExit("No labeled matches in this split.")
    ir = np.mean(ratios, axis=0)
    np.savez(root / "reprojection.npz", thresholds=thresholds, ir=ir, rmse=rmse)
    if rmse:
        print(f"Mean frame RMSE (positive depth): {np.mean(rmse):.4f} px")
    for threshold, ratio in zip(thresholds, ir):
        print(f"{threshold:.1f} px: {ratio:.2%}")


if __name__ == "__main__":
    main()
