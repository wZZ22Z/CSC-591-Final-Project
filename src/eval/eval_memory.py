from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any, Dict, List

from src.utils.config import load_yaml, resolve_model_alias
from src.utils.io import ensure_dir, save_text
from src.utils.logging import get_logger
from src.utils.model_loader import load_model_config


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Compute theoretical KV cache memory table.")
    p.add_argument("--config", type=str, required=True, help="Path to quant YAML config")
    p.add_argument("--output-root", type=str, default="outputs/quant_eval", help="Output root")
    return p.parse_args()


def _get_model_dims(model_cfg: Any) -> Dict[str, int]:
    num_layers = int(model_cfg.num_hidden_layers)
    num_attention_heads = int(model_cfg.num_attention_heads)
    hidden_size = int(model_cfg.hidden_size)
    num_kv_heads = int(getattr(model_cfg, "num_key_value_heads", num_attention_heads))
    head_dim = hidden_size // num_attention_heads
    return {
        "num_layers": num_layers,
        "num_attention_heads": num_attention_heads,
        "num_kv_heads": num_kv_heads,
        "head_dim": head_dim,
    }


def _memory_bits(
    batch_size: int,
    seq_len: int,
    num_layers: int,
    num_kv_heads: int,
    head_dim: int,
    k_bits: int,
    v_bits: int,
    k_granularity: str,
    v_granularity: str,
    scale_bits: int,
    include_scale_overhead: bool,
    is_quantized: bool,
) -> int:
    payload = batch_size * seq_len * num_layers * num_kv_heads * head_dim * (k_bits + v_bits)
    if not include_scale_overhead or not is_quantized:
        return payload

    def _scale_count(granularity: str) -> int:
        if granularity == "per_channel":
            return batch_size * num_layers * num_kv_heads * head_dim
        if granularity == "per_token":
            return batch_size * num_layers * num_kv_heads * seq_len
        raise ValueError(f"Unsupported granularity: {granularity}")

    k_scale = _scale_count(k_granularity) * scale_bits
    v_scale = _scale_count(v_granularity) * scale_bits
    return payload + k_scale + v_scale


def _bits_to_mb(bits: int) -> float:
    return bits / 8.0 / (1024.0 ** 2)


def main() -> None:
    args = parse_args()
    logger = get_logger("eval_memory")

    cfg = load_yaml(args.config)
    model_id = cfg["model"]
    alias = resolve_model_alias(model_id)
    out_dir = ensure_dir(Path(args.output_root) / alias / "memory")

    model_cfg = load_model_config(model_id, trust_remote_code=bool(cfg.get("trust_remote_code", False)))
    dims = _get_model_dims(model_cfg)

    batch_size = int(cfg.get("batch_size", 1))
    contexts: List[int] = [int(x) for x in cfg.get("context_lengths", [512, 1024, 2048, 4096])]
    include_scale_overhead = bool(cfg.get("include_scale_overhead", True))
    scale_bits = int(cfg.get("scale_bits", 16))

    quant_settings: List[Dict[str, Any]] = cfg["quant_settings"]

    rows = []
    for entry in quant_settings:
        name = entry["name"]
        is_quantized = name.lower() != "baseline"
        if name.lower() == "baseline":
            k_bits = int(entry.get("k_bits", 16))
            v_bits = int(entry.get("v_bits", 16))
            k_granularity = entry.get("k_granularity", "none")
            v_granularity = entry.get("v_granularity", "none")
        else:
            k_bits = int(entry["k_bits"])
            v_bits = int(entry["v_bits"])
            k_granularity = entry.get("k_granularity", "per_channel")
            v_granularity = entry.get("v_granularity", "per_token")

        for ctx in contexts:
            bits = _memory_bits(
                batch_size=batch_size,
                seq_len=ctx,
                num_layers=dims["num_layers"],
                num_kv_heads=dims["num_kv_heads"],
                head_dim=dims["head_dim"],
                k_bits=k_bits,
                v_bits=v_bits,
                k_granularity=k_granularity,
                v_granularity=v_granularity,
                scale_bits=scale_bits,
                include_scale_overhead=include_scale_overhead,
                is_quantized=is_quantized,
            )
            rows.append(
                {
                    "model": model_id,
                    "config": name,
                    "context_len": ctx,
                    "k_bits": k_bits,
                    "v_bits": v_bits,
                    "k_granularity": k_granularity,
                    "v_granularity": v_granularity,
                    "memory_mb": round(_bits_to_mb(bits), 4),
                }
            )

    csv_path = out_dir / "memory_table.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    formula = (
        "KV payload bits = B * T * L * H_kv * D * (bK + bV)\n"
        "If granularity='per_channel': scale_count = B * L * H_kv * D\n"
        "If granularity='per_token': scale_count = B * L * H_kv * T\n"
        "K-scale bits = scale_count(K granularity) * bS\n"
        "V-scale bits = scale_count(V granularity) * bS\n"
        "Total bits = payload + K-scale + V-scale (quantized entries only, if scale overhead enabled)"
    )

    md_lines = [
        f"# KV Memory Estimation ({alias})",
        "",
        "## Formula",
        "```",
        formula,
        "```",
        "",
        "## Model Dimensions",
        f"- num_layers: {dims['num_layers']}",
        f"- num_kv_heads: {dims['num_kv_heads']}",
        f"- head_dim: {dims['head_dim']}",
        f"- batch_size: {batch_size}",
        f"- include_scale_overhead: {include_scale_overhead}",
        f"- scale_bits: {scale_bits}",
        "",
        f"CSV table: `{csv_path}`",
    ]
    save_text(out_dir / "memory_summary.md", "\n".join(md_lines) + "\n")

    logger.info("Saved memory evaluation to %s", out_dir)


if __name__ == "__main__":
    main()
