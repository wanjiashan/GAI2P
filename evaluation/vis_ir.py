import matplotlib.pyplot as plt
import numpy as np

from .calc_result import result_path


if __name__ == "__main__":
    root = result_path()
    with np.load(root / "reprojection.npz") as data:
        plt.plot(data["thresholds"], data["ir"] * 100, label="GAI2P")
    plt.xlabel("Threshold (pixels)")
    plt.ylabel("Inlier ratio (%)")
    plt.ylim(0, 100)
    plt.legend()
    plt.tight_layout()
    plt.savefig(root / "ir.png", dpi=600)
    plt.close()
