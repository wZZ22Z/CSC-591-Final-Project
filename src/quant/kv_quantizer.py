from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional, Tuple

import torch

from src.analysis.common import normalize_kv_pair, to_legacy_past_key_values
from src.quant.quant_utils import fake_quantize


@dataclass
class KVQuantConfig:
    k_bits: int
    v_bits: int
    k_granularity: str = "per_channel"
    v_granularity: str = "per_token"
    clip_percentile: Optional[float] = None
    outlier_guard_factor: float = 0.0
    quant_mode: str = "symmetric"


class AsymmetricKVQuantizer:
    def __init__(self, config: KVQuantConfig) -> None:
        if config.k_bits not in (2, 4):
            raise ValueError(f"k_bits must be 2 or 4, got {config.k_bits}")
        if config.v_bits not in (2, 4):
            raise ValueError(f"v_bits must be 2 or 4, got {config.v_bits}")
        valid_granularity = {"per_channel", "per_token"}
        if config.k_granularity not in valid_granularity:
            raise ValueError(
                f"Unsupported K granularity: {config.k_granularity}. "
                f"Expected one of {sorted(valid_granularity)}"
            )
        if config.v_granularity not in valid_granularity:
            raise ValueError(
                f"Unsupported V granularity: {config.v_granularity}. "
                f"Expected one of {sorted(valid_granularity)}"
            )
        self.cfg = config

    def quantize_k(self, k: torch.Tensor) -> torch.Tensor:
        return fake_quantize(
            k,
            n_bits=self.cfg.k_bits,
            granularity=self.cfg.k_granularity,
            clip_percentile=self.cfg.clip_percentile,
            outlier_guard_factor=self.cfg.outlier_guard_factor,
            quant_mode=self.cfg.quant_mode,
        )

    def quantize_v(self, v: torch.Tensor) -> torch.Tensor:
        return fake_quantize(
            v,
            n_bits=self.cfg.v_bits,
            granularity=self.cfg.v_granularity,
            clip_percentile=self.cfg.clip_percentile,
            outlier_guard_factor=self.cfg.outlier_guard_factor,
            quant_mode=self.cfg.quant_mode,
        )

    def quantize_kv_pair(
        self,
        k: torch.Tensor,
        v: torch.Tensor,
        seq_len_hint: Optional[int] = None,
        assume_bhtd: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if assume_bhtd:
            k_norm, v_norm = k, v
        else:
            k_norm, v_norm = normalize_kv_pair(k, v, seq_len_hint=seq_len_hint)
        k_q = self.quantize_k(k_norm)
        v_q = self.quantize_v(v_norm)
        return k_q, v_q

    def quantize_past_key_values(
        self,
        past_key_values: Any,
        seq_len_hint: Optional[int] = None,
        assume_bhtd: bool = True,
    ) -> Tuple[Tuple[torch.Tensor, torch.Tensor], ...]:
        legacy = to_legacy_past_key_values(past_key_values)
        out = []
        for layer_cache in legacy:
            if len(layer_cache) < 2:
                raise ValueError("Each layer cache must at least contain (key, value)")
            key, value = layer_cache[:2]
            qk, qv = self.quantize_kv_pair(
                key,
                value,
                seq_len_hint=seq_len_hint,
                assume_bhtd=assume_bhtd,
            )
            out.append((qk, qv))
        return tuple(out)

    def quantize_past_key_values_incremental(
        self,
        new_past_key_values: Any,
        prev_quantized_past_key_values: Any | None = None,
    ) -> Tuple[Tuple[torch.Tensor, torch.Tensor], ...]:
        """
        Quantize only newly appended KV cache tokens, keeping older cache values unchanged.
        This avoids repeated quantize->dequantize accumulation on old tokens.
        """
        new_legacy = to_legacy_past_key_values(new_past_key_values)
        prev_legacy = (
            to_legacy_past_key_values(prev_quantized_past_key_values)
            if prev_quantized_past_key_values is not None
            else None
        )

        if prev_legacy is not None and len(prev_legacy) != len(new_legacy):
            prev_legacy = None

        out = []
        for layer_idx, layer_cache in enumerate(new_legacy):
            if len(layer_cache) < 2:
                raise ValueError("Each layer cache must at least contain (key, value)")
            key, value = layer_cache[:2]

            if key.ndim != 4 or value.ndim != 4:
                raise ValueError(
                    "Expected KV cache tensor layout [B,H,T,D] for incremental quantization, "
                    f"got K={tuple(key.shape)} V={tuple(value.shape)}"
                )

            prev_k = None
            prev_v = None
            if prev_legacy is not None:
                prev_k, prev_v = prev_legacy[layer_idx][:2]
                if prev_k.ndim != 4 or prev_v.ndim != 4:
                    prev_k, prev_v = None, None

            if prev_k is None or prev_v is None:
                qk = self.quantize_k(key)
                qv = self.quantize_v(value)
                out.append((qk, qv))
                continue

            prev_len = int(prev_k.shape[2])
            curr_len = int(key.shape[2])
            if prev_len <= 0 or prev_len > curr_len:
                qk = self.quantize_k(key)
                qv = self.quantize_v(value)
                out.append((qk, qv))
                continue

            if prev_len == curr_len:
                out.append((prev_k, prev_v))
                continue

            new_k = key[:, :, prev_len:, :].contiguous()
            new_v = value[:, :, prev_len:, :].contiguous()
            q_new_k = self.quantize_k(new_k)
            q_new_v = self.quantize_v(new_v)

            qk = torch.cat([prev_k, q_new_k], dim=2).contiguous()
            qv = torch.cat([prev_v, q_new_v], dim=2).contiguous()
            out.append((qk, qv))

        return tuple(out)
