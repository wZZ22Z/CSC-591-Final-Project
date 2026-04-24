from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np

from src.utils.io import ensure_dir, load_json
from src.utils.logging import get_logger


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Plot channel-aggregated K/V outlier curves.")
    p.add_argument("--stats", type=str, required=True, help="Path to stats.json")
    p.add_argument("--output-dir", type=str, required=True, help="Output dir for PNGs")
    return p.parse_args()


def _avg_arrays(items: List[List[float]]) -> np.ndarray:
    arr = np.asarray(items, dtype=np.float64)
    return arr.mean(axis=0)


def main() -> None:
    args = parse_args()
    logger = get_logger("plot_channel_outliers")

    stats = load_json(args.stats)
    alias = stats.get("meta", {}).get("alias", "model")
    out_dir = ensure_dir(args.output_dir)

    grouped: Dict[str, Dict[str, List[List[float]]]] = defaultdict(lambda: defaultdict(list))

    for row in stats.get("channel_stats", []):
        key = f"layer{row['layer']:02d}_{row['mode']}_head{row['head'] if row['head'] is not None else 'all'}"
        for metric in ["k_max", "k_mean", "k_std", "v_max", "v_mean", "v_std"]:
            grouped[key][metric].append(row[metric])

    for key, metrics in grouped.items():
        k_max = _avg_arrays(metrics["k_max"])
        k_mean = _avg_arrays(metrics["k_mean"])
        k_std = _avg_arrays(metrics["k_std"])
        v_max = _avg_arrays(metrics["v_max"])
        v_mean = _avg_arrays(metrics["v_mean"])
        v_std = _avg_arrays(metrics["v_std"])

        x = np.arange(len(k_max))

        fig, axes = plt.subplots(1, 3, figsize=(16, 4.5), constrained_layout=True)

        axes[0].plot(x, k_max, label="K", linewidth=1.5)
        axes[0].plot(x, v_max, label="V", linewidth=1.5)
        axes[0].set_title("max(abs) over tokens")
        axes[0].set_xlabel("Channel index")
        axes[0].set_ylabel("Magnitude")
        axes[0].legend()

        axes[1].plot(x, k_mean, label="K", linewidth=1.5)
        axes[1].plot(x, v_mean, label="V", linewidth=1.5)
        axes[1].set_title("mean(abs) over tokens")
        axes[1].set_xlabel("Channel index")
        axes[1].set_ylabel("Magnitude")
        axes[1].legend()

        axes[2].plot(x, k_std, label="K", linewidth=1.5)
        axes[2].plot(x, v_std, label="V", linewidth=1.5)
        axes[2].set_title("std(abs) over tokens")
        axes[2].set_xlabel("Channel index")
        axes[2].set_ylabel("Magnitude")
        axes[2].legend()

        fig.suptitle(f"{alias} | {key} | Channel outlier profile")
        out_path = Path(out_dir) / f"channel_outlier_{key}.png"
        fig.savefig(out_path, dpi=180)
        plt.close(fig)

    logger.info("Saved channel outlier plots to %s", out_dir)


if __name__ == "__main__":
    main()
