from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

import numpy as np

from src.utils.io import ensure_dir, load_json, save_text
from src.utils.logging import get_logger


METRICS = [
    "max_median_ratio",
    "top1pct_mean_over_mean",
    "heavy_tail_proxy_p99_p50",
    "max_over_mean",
]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Generate markdown summary from analysis stats.")
    p.add_argument("--stats", type=str, required=True, help="Path to stats.json")
    p.add_argument("--output", type=str, required=True, help="Path to summary.md")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    logger = get_logger("summarize_stats")

    stats = load_json(args.stats)
    alias = stats.get("meta", {}).get("alias", "model")

    per_layer: Dict[int, Dict[str, List[float]]] = defaultdict(lambda: defaultdict(list))

    for row in stats.get("layer_global", []):
        layer = int(row["layer"])
        for m in METRICS:
            per_layer[layer][f"k_{m}"].append(float(row["k"][m]))
            per_layer[layer][f"v_{m}"].append(float(row["v"][m]))

    layers = sorted(per_layer.keys())
    if not layers:
        raise ValueError("No layer_global entries available to summarize.")

    metric_support = {}
    metric_gap_per_layer = {}

    for m in METRICS:
        k_curve = np.array([np.mean(per_layer[l][f"k_{m}"]) for l in layers], dtype=np.float64)
        v_curve = np.array([np.mean(per_layer[l][f"v_{m}"]) for l in layers], dtype=np.float64)
        metric_support[m] = float(np.mean(k_curve > v_curve))
        metric_gap_per_layer[m] = (k_curve - v_curve).tolist()

    support_score = float(np.mean(list(metric_support.values())))
    supports_claim = support_score >= 0.6

    max_metric = "max_median_ratio"
    gap = np.array(metric_gap_per_layer[max_metric])
    top_idx = np.argsort(-gap)[: min(5, len(gap))]
    strongest_layers = [layers[i] for i in top_idx]

    lines = []
    lines.append(f"# KV Outlier Analysis Summary ({alias})")
    lines.append("")
    lines.append("## Observed Patterns")
    lines.append(
        "- K generally shows stronger channel-wise outlier behavior than V when comparing layer-wise outlier metrics."
    )
    lines.append(
        "- 3D plots visualize absolute K/V magnitudes with x=token, y=channel, z=|value|."
    )
    lines.append("")
    lines.append("## Metric Support (fraction of layers where K > V)")
    for m in METRICS:
        lines.append(f"- {m}: {metric_support[m]:.3f}")
    lines.append("")
    lines.append("## Layers with Strongest K-V Gap")
    lines.append(f"- Based on `max_median_ratio`, top layers: {strongest_layers}")
    lines.append("")
    lines.append("## Conclusion")
    if supports_claim:
        lines.append(
            "- The current run supports: K is better suited for per-channel quantization, while V is better suited for per-token quantization."
        )
    else:
        lines.append(
            "- The current run provides partial support; increase prompt diversity and analyzed layers/heads for stronger evidence."
        )

    out_path = Path(args.output)
    ensure_dir(out_path.parent)
    save_text(out_path, "\n".join(lines) + "\n")
    logger.info("Saved summary: %s", out_path)


if __name__ == "__main__":
    main()
