from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import torch


@dataclass
class QuantResult:
    q: torch.Tensor
    scale: torch.Tensor
    dequant: torch.Tensor


def _quantile_abs(x: torch.Tensor, q: float, dim: Tuple[int, ...], keepdim: bool = True) -> torch.Tensor:
    assert 0.0 < q <= 1.0
    x_abs = x.abs()
    if len(dim) == 1:
        return torch.quantile(x_abs, q=q, dim=dim[0], keepdim=keepdim)

    moved = x_abs
    sorted_dims = sorted(dim)
    for idx, d in enumerate(sorted_dims):
        moved = moved.movedim(d - idx, -1)
    flat = moved.flatten(start_dim=-(len(sorted_dims)), end_dim=-1)
    out = torch.quantile(flat, q=q, dim=-1, keepdim=keepdim)

    if keepdim:
        out_shape = list(x.shape)
        for d in dim:
            out_shape[d] = 1
        out = out.reshape(out_shape)
    return out


def _reduce_dims_for_granularity(granularity: str) -> Tuple[int, ...]:
    if granularity == "per_channel":
        # x: [B, H, T, D], per-channel scale over tokens.
        return (2,)
    if granularity == "per_token":
        # x: [B, H, T, D], per-token scale over channels.
        return (3,)
    raise ValueError(f"Unsupported granularity: {granularity}")


def _quantile(x: torch.Tensor, q: float, dim: Tuple[int, ...], keepdim: bool = True) -> torch.Tensor:
    assert 0.0 <= q <= 1.0
    if len(dim) == 1:
        return torch.quantile(x, q=q, dim=dim[0], keepdim=keepdim)

    moved = x
    sorted_dims = sorted(dim)
    for idx, d in enumerate(sorted_dims):
        moved = moved.movedim(d - idx, -1)
    flat = moved.flatten(start_dim=-(len(sorted_dims)), end_dim=-1)
    out = torch.quantile(flat, q=q, dim=-1, keepdim=keepdim)

    if keepdim:
        out_shape = list(x.shape)
        for d in dim:
            out_shape[d] = 1
        out = out.reshape(out_shape)
    return out


def _clip_for_symmetric(
    x_fp: torch.Tensor,
    reduce_dims: Tuple[int, ...],
    clip_percentile: Optional[float],
    outlier_guard_factor: float,
    eps: float,
) -> torch.Tensor:
    if clip_percentile is not None:
        if not (0.0 < clip_percentile <= 100.0):
            raise ValueError(f"clip_percentile must be in (0,100], got {clip_percentile}")
        clip_q = clip_percentile / 100.0
        clip_abs = _quantile_abs(x_fp, q=clip_q, dim=reduce_dims, keepdim=True)
        return torch.clamp(x_fp, min=-clip_abs, max=clip_abs)

    if outlier_guard_factor and outlier_guard_factor > 0:
        mean_abs = x_fp.abs().mean(dim=reduce_dims, keepdim=True)
        guard = torch.clamp(mean_abs * outlier_guard_factor, min=eps)
        return torch.clamp(x_fp, min=-guard, max=guard)

    return x_fp


def _clip_for_asymmetric(
    x_fp: torch.Tensor,
    reduce_dims: Tuple[int, ...],
    clip_percentile: Optional[float],
    outlier_guard_factor: float,
) -> torch.Tensor:
    if clip_percentile is not None:
        if not (0.0 < clip_percentile <= 100.0):
            raise ValueError(f"clip_percentile must be in (0,100], got {clip_percentile}")
        alpha = (100.0 - clip_percentile) / 200.0
        low = _quantile(x_fp, q=alpha, dim=reduce_dims, keepdim=True)
        high = _quantile(x_fp, q=1.0 - alpha, dim=reduce_dims, keepdim=True)
        return torch.clamp(x_fp, min=low, max=high)

    if outlier_guard_factor and outlier_guard_factor > 0:
        mean = x_fp.mean(dim=reduce_dims, keepdim=True)
        std = x_fp.std(dim=reduce_dims, keepdim=True)
        low = mean - outlier_guard_factor * std
        high = mean + outlier_guard_factor * std
        return torch.clamp(x_fp, min=low, max=high)

    return x_fp


def symmetric_linear_quantize(
    x: torch.Tensor,
    n_bits: int,
    granularity: str,
    clip_percentile: Optional[float] = None,
    outlier_guard_factor: float = 0.0,
    eps: float = 1e-8,
) -> QuantResult:
    if n_bits not in (2, 4):
        raise ValueError(f"n_bits must be in {{2, 4}}, got {n_bits}")
    if x.ndim != 4:
        raise ValueError(f"Expected 4D tensor [B,H,T,D], got {tuple(x.shape)}")

    x_fp = x.float()
    reduce_dims = _reduce_dims_for_granularity(granularity)

    x_clip = _clip_for_symmetric(
        x_fp=x_fp,
        reduce_dims=reduce_dims,
        clip_percentile=clip_percentile,
        outlier_guard_factor=outlier_guard_factor,
        eps=eps,
    )
    max_abs = x_clip.abs().amax(dim=reduce_dims, keepdim=True)

    qmax = (2 ** (n_bits - 1)) - 1
    qmin = -(2 ** (n_bits - 1))
    scale = torch.clamp(max_abs / float(qmax), min=eps)

    q = torch.round(x_clip / scale).clamp(qmin, qmax)
    q_int = q.to(torch.int8)
    dequant = q_int.float() * scale
    return QuantResult(q=q_int, scale=scale, dequant=dequant.to(x.dtype))


def asymmetric_minmax_quantize(
    x: torch.Tensor,
    n_bits: int,
    granularity: str,
    clip_percentile: Optional[float] = None,
    outlier_guard_factor: float = 0.0,
    eps: float = 1e-8,
) -> QuantResult:
    if n_bits not in (2, 4):
        raise ValueError(f"n_bits must be in {{2, 4}}, got {n_bits}")
    if x.ndim != 4:
        raise ValueError(f"Expected 4D tensor [B,H,T,D], got {tuple(x.shape)}")

    x_fp = x.float()
    reduce_dims = _reduce_dims_for_granularity(granularity)

    x_clip = _clip_for_asymmetric(
        x_fp=x_fp,
        reduce_dims=reduce_dims,
        clip_percentile=clip_percentile,
        outlier_guard_factor=outlier_guard_factor,
    )

    x_min = x_clip.amin(dim=reduce_dims, keepdim=True)
    x_max = x_clip.amax(dim=reduce_dims, keepdim=True)
    levels = (2 ** n_bits) - 1
    scale = torch.clamp((x_max - x_min) / float(levels), min=eps)

    q = torch.round((x_clip - x_min) / scale).clamp(0, levels)
    q_int = q.to(torch.int8)
    dequant = q_int.float() * scale + x_min
    return QuantResult(q=q_int, scale=scale, dequant=dequant.to(x.dtype))


def fake_quantize(
    x: torch.Tensor,
    n_bits: int,
    granularity: str,
    clip_percentile: Optional[float] = None,
    outlier_guard_factor: float = 0.0,
    quant_mode: str = "symmetric",
) -> torch.Tensor:
    if quant_mode == "symmetric":
        return symmetric_linear_quantize(
            x=x,
            n_bits=n_bits,
            granularity=granularity,
            clip_percentile=clip_percentile,
            outlier_guard_factor=outlier_guard_factor,
        ).dequant
    if quant_mode == "asymmetric_minmax":
        return asymmetric_minmax_quantize(
            x=x,
            n_bits=n_bits,
            granularity=granularity,
            clip_percentile=clip_percentile,
            outlier_guard_factor=outlier_guard_factor,
        ).dequant
    raise ValueError(f"Unsupported quant_mode: {quant_mode}")


def _self_test() -> None:
    torch.manual_seed(0)
    x = torch.randn(2, 4, 16, 8, dtype=torch.float32)
    x[0, 0, 0, 0] = 120.0

    out_k = symmetric_linear_quantize(x, n_bits=2, granularity="per_channel", outlier_guard_factor=16.0)
    out_v = symmetric_linear_quantize(x, n_bits=4, granularity="per_token", clip_percentile=99.0)
    out_a = asymmetric_minmax_quantize(x, n_bits=4, granularity="per_token", clip_percentile=99.0)

    assert out_k.dequant.shape == x.shape
    assert out_v.dequant.shape == x.shape
    assert out_a.dequant.shape == x.shape
    assert out_k.scale.shape == (2, 4, 1, 8)
    assert out_v.scale.shape == (2, 4, 16, 1)
    print("quant_utils self-test passed")


if __name__ == "__main__":
    _self_test()
