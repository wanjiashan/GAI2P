import argparse
from pathlib import Path

import numpy as np

from data.options import dataset_name


def result_path():
    parser = argparse.ArgumentParser(description="Summarize labeled registration results")
    parser.add_argument("dataset", type=dataset_name, nargs="?", default="kitti")
    parser.add_argument("--split", choices=["val", "test"], default="val")
    parser.add_argument("--eval-path", "--eval_path", "--eval_results_path", default="eval_results")
    args = parser.parse_args()
    return Path(args.eval_path) / args.dataset / args.split


def dist_with_thrs(r_error, t_error, r_thrs, t_thrs):
    success = (r_error < r_thrs) & (t_error < t_thrs)
    print(f"RRE < {r_thrs}°, RTE < {t_thrs} m: {success.sum()}/{len(success)} ({success.mean():.2%})")
    if success.any():
        for name, errors in [("RRE", r_error), ("RTE", t_error)]:
            values = errors[success]
            print(f"{name}: {values.mean():.2f} ± {values.std():.2f}")


if __name__ == "__main__":
    with np.load(result_path() / "metrics.npz") as metrics:
        if not metrics["t_error"].size:
            raise SystemExit("No ground-truth poses in this split. Only predictions are available.")
        for rotation, translation in [(1e5, 1e5), (45, 10), (10, 5)]:
            dist_with_thrs(metrics["r_error"], metrics["t_error"], rotation, translation)
