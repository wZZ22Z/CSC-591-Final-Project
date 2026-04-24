from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

import matplotlib.pyplot as plt
import numpy as np

from src.utils.io import ensure_dir, save_text
from src.utils.logging import get_logger


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Analyze context-length sensitivity from quality results.")
    p.add_argument("--quality-json", type=str, required=True, help="Path to quality_results.json")
    p.add_argument("--output-dir", type=str, required=True, help="Output dir")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    logger = get_logger("eval_context_scaling")

    with Path(args.quality_json).open("r", encoding="utf-8") as f:
        rows: List[Dict[str, Any]] = json.load(f)

    out_dir = ensure_dir(args.output_dir)

    by_cfg = defaultdict(list)
    for r in rows:
        by_cfg[r["config"]].append(r)

    for cfg, vals in by_cfg.items():
        vals.sort(key=lambda x: x["context_len"])

    baseline_name = "baseline"
    if baseline_name not in by_cfg:
        raise ValueError("quality_results.json must include a 'baseline' config")

    baseline_map = {r["context_len"]: r["perplexity"] for r in by_cfg[baseline_name]}

    fig, ax = plt.subplots(1, 1, figsize=(8, 4.8), constrained_layout=True)
    for cfg, vals in sorted(by_cfg.items()):
        if cfg == baseline_name:
            continue
        xs, ys = [], []
        for r in vals:
            ctx = r["context_len"]
            if ctx in baseline_map and np.isfinite(r["perplexity"]):
                xs.append(ctx)
                ys.append(r["perplexity"] - baseline_map[ctx])
        if xs:
            ax.plot(xs, ys, marker="o", label=cfg)

    ax.axhline(0.0, color="black", linewidth=1.0)
    ax.set_title("Context scaling sensitivity (PPL delta vs baseline)")
    ax.set_xlabel("Context length")
    ax.set_ylabel("Perplexity delta (quant - baseline)")
    ax.legend()
    fig.savefig(Path(out_dir) / "context_scaling_delta_vs_baseline.png", dpi=180)
    plt.close(fig)

    # Text summary of best quant config at each context.
    lines = ["# Context Scaling Summary", ""]
    contexts = sorted({r["context_len"] for r in rows})

    for ctx in contexts:
        candidates = [r for r in rows if r["context_len"] == ctx and r["config"] != baseline_name]
        candidates = [r for r in candidates if np.isfinite(r["perplexity"])]
        if not candidates:
            lines.append(f"- ctx={ctx}: no valid quantized result")
            continue
        best = min(candidates, key=lambda x: x["perplexity"])
        base = baseline_map.get(ctx, float("nan"))
        delta = best["perplexity"] - base
        lines.append(
            f"- ctx={ctx}: best quant config={best['config']} ppl={best['perplexity']:.4f} (delta vs baseline={delta:.4f})"
        )

    save_text(Path(out_dir) / "context_scaling_summary.md", "\n".join(lines) + "\n")
    logger.info("Saved context scaling outputs to %s", out_dir)


if __name__ == "__main__":
    main()
