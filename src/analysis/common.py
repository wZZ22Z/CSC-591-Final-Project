from __future__ import annotations

from typing import Any, Dict, Iterable, List, Sequence, Tuple

import numpy as np
import torch


def to_legacy_past_key_values(past_key_values: Any) -> Tuple[Tuple[torch.Tensor, torch.Tensor], ...]:
    if past_key_values is None:
        return tuple()

    if hasattr(past_key_values, "to_legacy_cache"):
        past_key_values = past_key_values.to_legacy_cache()

    if isinstance(past_key_values, tuple):
        return past_key_values  # type: ignore[return-value]

    if isinstance(past_key_values, list):
        return tuple(past_key_values)  # type: ignore[return-value]

    raise TypeError(f"Unsupported past_key_values type: {type(past_key_values)}")


def to_model_past_key_values(past_key_values: Any) -> Any:
    """
    Convert legacy tuple/list cache to the cache type expected by newer Transformers
    model forwards (e.g. DynamicCache). If conversion is unavailable, return legacy.
    """
    if past_key_values is None:
        return None

    # Already a modern cache object.
    if hasattr(past_key_values, "get_seq_length"):
        return past_key_values

    legacy = to_legacy_past_key_values(past_key_values)

    try:
        from transformers.cache_utils import DynamicCache
    except Exception:
        return legacy

    try:
        return DynamicCache.from_legacy_cache(legacy)
    except Exception:
        return legacy


def _normalize_4d_layout(t: torch.Tensor, seq_len_hint: int | None = None) -> torch.Tensor:
    """
    Convert common KV layouts to [batch, kv_heads, seq_len, head_dim].
    """
    if t.ndim != 4:
        raise ValueError(f"Expected 4D tensor, got shape={tuple(t.shape)}")

    b0, d1, d2, d3 = t.shape

    # [batch, heads, seq, dim]
    if seq_len_hint is not None and d2 == seq_len_hint:
        return t

    # [batch, seq, heads, dim]
    if seq_len_hint is not None and d1 == seq_len_hint:
        return t.permute(0, 2, 1, 3).contiguous()

    # [seq, batch, heads, dim]
    if seq_len_hint is not None and b0 == seq_len_hint:
        return t.permute(1, 2, 0, 3).contiguous()

    # [batch, heads, dim, seq]
    if seq_len_hint is not None and d3 == seq_len_hint:
        return t.permute(0, 1, 3, 2).contiguous()

    # Fallback heuristic when no reliable hint is available.
    # Assume the largest non-batch dimension is seq_len.
    non_batch = [d1, d2, d3]
    seq_axis = int(np.argmax(non_batch)) + 1
    if seq_axis == 1:
        return t.permute(0, 2, 1, 3).contiguous()
    if seq_axis == 2:
        return t
    return t.permute(0, 1, 3, 2).contiguous()


def normalize_kv_pair(
    k: torch.Tensor,
    v: torch.Tensor,
    seq_len_hint: int | None = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    k_norm = _normalize_4d_layout(k, seq_len_hint=seq_len_hint)
    v_norm = _normalize_4d_layout(v, seq_len_hint=seq_len_hint)
    return k_norm, v_norm


def aggregate_channel_stats(x: torch.Tensor) -> Dict[str, np.ndarray]:
    """
    x: [B, H, T, D] -> channel arrays [D]
    Aggregates token dimension first, then averages over batch and heads.
    """
    abs_x = x.abs()
    max_per_channel = abs_x.amax(dim=2).mean(dim=(0, 1)).float().detach().cpu().numpy()
    mean_per_channel = abs_x.mean(dim=2).mean(dim=(0, 1)).float().detach().cpu().numpy()
    std_per_channel = abs_x.std(dim=2).mean(dim=(0, 1)).float().detach().cpu().numpy()
    return {
        "max": max_per_channel,
        "mean": mean_per_channel,
        "std": std_per_channel,
    }


def aggregate_channel_stats_for_head(x: torch.Tensor, head_idx: int) -> Dict[str, np.ndarray]:
    """
    x: [B, H, T, D] -> channel arrays [D] for a selected head.
    """
    abs_x = x[:, head_idx].abs()  # [B, T, D]
    max_per_channel = abs_x.amax(dim=1).mean(dim=0).float().detach().cpu().numpy()
    mean_per_channel = abs_x.mean(dim=1).mean(dim=0).float().detach().cpu().numpy()
    std_per_channel = abs_x.std(dim=1).mean(dim=0).float().detach().cpu().numpy()
    return {
        "max": max_per_channel,
        "mean": mean_per_channel,
        "std": std_per_channel,
    }


def layer_outlier_metrics(x: torch.Tensor) -> Dict[str, float]:
    """
    x: [B, H, T, D]
    Build channel-wise magnitudes from max over tokens, then compute global ratios.
    """
    channel_mag = x.abs().amax(dim=2).reshape(-1).float().detach().cpu().numpy()
    channel_mag = np.maximum(channel_mag, 1e-12)

    max_val = float(np.max(channel_mag))
    med_val = float(np.median(channel_mag))
    mean_val = float(np.mean(channel_mag))
    p99 = float(np.percentile(channel_mag, 99.0))
    p50 = float(np.percentile(channel_mag, 50.0))

    topk = max(1, int(0.01 * channel_mag.size))
    top1_mean = float(np.mean(np.sort(channel_mag)[-topk:]))

    return {
        "max_median_ratio": max_val / max(med_val, 1e-12),
        "top1pct_mean_over_mean": top1_mean / max(mean_val, 1e-12),
        "heavy_tail_proxy_p99_p50": p99 / max(p50, 1e-12),
        "max_over_mean": max_val / max(mean_val, 1e-12),
    }


def safe_float_list(values: np.ndarray | Sequence[float]) -> List[float]:
    arr = np.asarray(values, dtype=np.float64)
    return [float(v) for v in arr.tolist()]


def head_indices_to_use(num_heads: int, selected_heads: Iterable[int]) -> List[int]:
    out = []
    for h in selected_heads:
        if 0 <= h < num_heads:
            out.append(h)
    return sorted(set(out))
