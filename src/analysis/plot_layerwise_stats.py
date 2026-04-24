from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np

from src.utils.io import ensure_dir, load_json
from src.utils.logging import get_logger


METRICS = [
    "max_median_ratio",
    "top1pct_mean_over_mean",
    "heavy_tail_proxy_p99_p50",
    "max_over_mean",
]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Plot layer-wise global outlier metrics for K vs V.")
    p.add_argument("--stats", type=str, required=True, help="Path to stats.json")
    p.add_argument("--output-dir", type=str, required=True, help="Output figure directory")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    logger = get_logger("plot_layerwise_stats")

    data = load_json(args.stats)
    alias = data.get("meta", {}).get("alias", "model")
    out_dir = ensure_dir(args.output_dir)

    layer_map: Dict[int, Dict[str, List[float]]] = defaultdict(lambda: defaultdict(list))
    for row in data.get("layer_global", []):
        layer = int(row["layer"])
        for metric in METRICS:
            layer_map[layer][f"k_{metric}"].append(float(row["k"][metric]))
            layer_map[layer][f"v_{metric}"].append(float(row["v"][metric]))

    layers = sorted(layer_map.keys())
    if not layers:
        raise ValueError("No layer_global entries found in stats.json")

    for metric in METRICS:
        k_vals = [np.mean(layer_map[l][f"k_{metric}"]) for l in layers]
        v_vals = [np.mean(layer_map[l][f"v_{metric}"]) for l in layers]

        fig, ax = plt.subplots(1, 1, figsize=(8, 4.5), constrained_layout=True)
        ax.plot(layers, k_vals, marker="o", label="K")
        ax.plot(layers, v_vals, marker="o", label="V")
        ax.set_title(f"{alias} | Layer-wise {metric}")
        ax.set_xlabel("Layer index")
        ax.set_ylabel(metric)
        ax.legend()

        out_path = Path(out_dir) / f"layerwise_{metric}.png"
        fig.savefig(out_path, dpi=180)
        plt.close(fig)

    logger.info("Saved layer-wise plots to %s", out_dir)


if __name__ == "__main__":
    main()
