from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from src.utils.io import ensure_dir, load_json
from src.utils.logging import get_logger


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Plot 3D K/V abs-value surfaces from collected stats.")
    p.add_argument("--stats", type=str, required=True, help="Path to stats.json")
    p.add_argument("--output-dir", type=str, required=True, help="Directory for figure PNGs")
    p.add_argument("--max-plots", type=int, default=24, help="Max number of 3D plots to render")
    p.add_argument("--token-count", type=int, default=200, help="Number of tokens to visualize per plot")
    p.add_argument(
        "--channel-count",
        type=int,
        default=200,
        help="Number of channels to visualize per plot",
    )
    return p.parse_args()


def _sample_indices(size: int, count: int) -> np.ndarray:
    if count <= 0:
        raise ValueError("sample count must be >= 1")
    n = min(size, count)
    if n == size:
        return np.arange(size, dtype=np.int64)
    return np.linspace(0, size - 1, num=n, dtype=np.int64)


def _sample_channel_token_grid(
    arr: np.ndarray, channel_count: int, token_count: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    channel_idx = _sample_indices(arr.shape[0], channel_count)
    token_idx = _sample_indices(arr.shape[1], token_count)
    sampled = arr[np.ix_(channel_idx, token_idx)]
    return sampled, channel_idx, token_idx


def _plot_bars(
    ax: plt.Axes,
    arr: np.ndarray,
    title: str,
    channel_idx: np.ndarray,
    token_idx: np.ndarray,
) -> None:
    # arr shape: [channels, tokens]
    ys = channel_idx.astype(np.float32)
    xs = token_idx.astype(np.float32)
    xx, yy = np.meshgrid(xs, ys)
    xx = xx.ravel()
    yy = yy.ravel()
    zz = np.zeros_like(xx, dtype=np.float32)
    dz = arr.ravel()

    norm = plt.Normalize(vmin=float(np.min(dz)), vmax=float(np.max(dz) + 1e-12))
    colors = plt.cm.magma(norm(dz))

    ax.bar3d(xx, yy, zz, 0.8, 0.8, dz, shade=True, color=colors, zsort="average")
    ax.set_title(title)
    ax.set_xlabel("Token")
    ax.set_ylabel("Channel")
    ax.set_zlabel("Abs Value")
    ax.view_init(elev=28, azim=-58)


def main() -> None:
    args = parse_args()
    logger = get_logger("plot_abs_3d")

    data = load_json(args.stats)
    out_dir = ensure_dir(args.output_dir)

    alias = data.get("meta", {}).get("alias", "model")
    # Backward-compatible with old key.
    samples = data.get("abs_samples", data.get("heatmap_samples", []))[: args.max_plots]

    for item in samples:
        prompt_idx = item["prompt_idx"]
        layer = item["layer"]
        head = item["head"]

        k_abs = np.asarray(item["k_abs_channel_token"], dtype=np.float32)
        v_abs = np.asarray(item["v_abs_channel_token"], dtype=np.float32)
        k_abs, ch_idx, tok_idx = _sample_channel_token_grid(
            k_abs, channel_count=args.channel_count, token_count=args.token_count
        )
        v_abs, _, _ = _sample_channel_token_grid(
            v_abs, channel_count=args.channel_count, token_count=args.token_count
        )

        fig = plt.figure(figsize=(16, 6), constrained_layout=True)
        ax_k = fig.add_subplot(1, 2, 1, projection="3d")
        ax_v = fig.add_subplot(1, 2, 2, projection="3d")

        _plot_bars(ax_k, k_abs, f"{alias} | L{layer} H{head} | |K|", ch_idx, tok_idx)
        _plot_bars(ax_v, v_abs, f"{alias} | L{layer} H{head} | |V|", ch_idx, tok_idx)

        out_path = (
            Path(out_dir)
            / (
                "abs3d_prompt"
                f"{prompt_idx:02d}_layer{layer:02d}_head{head:02d}"
                f"_t{k_abs.shape[1]:03d}_c{k_abs.shape[0]:03d}.png"
            )
        )
        fig.savefig(out_path, dpi=180)
        plt.close(fig)

    logger.info("Saved 3D abs-value plots to %s", out_dir)


if __name__ == "__main__":
    main()
