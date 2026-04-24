from __future__ import annotations

import argparse
import datetime as dt
from pathlib import Path
from typing import Any, Dict, List

import torch
from tqdm import tqdm

from src.analysis.common import (
    head_indices_to_use,
    layer_outlier_metrics,
    normalize_kv_pair,
    safe_float_list,
    to_legacy_past_key_values,
)
from src.utils.config import load_yaml, resolve_model_alias, resolve_model_name
from src.utils.io import ensure_dir, save_json
from src.utils.logging import get_logger
from src.utils.model_loader import load_tokenizer_and_model
from src.utils.ruler_data import load_ruler_hotpot_inputs
from src.utils.seed import set_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Collect KV outlier stats from model prefilling.")
    parser.add_argument("--config", type=str, required=True, help="Path to analysis YAML config.")
    parser.add_argument("--output-root", type=str, default="outputs/analysis", help="Root output dir.")
    return parser.parse_args()


def _load_config(path: str) -> Dict[str, Any]:
    cfg = load_yaml(path)
    required = ["model", "dtype", "selected_layers", "selected_heads"]
    missing = [k for k in required if k not in cfg]
    if missing:
        raise ValueError(f"Missing required config fields: {missing}")
    source = cfg.get("prompt_source", "manual")
    if source == "manual" and not cfg.get("prompts"):
        raise ValueError("Config must provide non-empty prompts when prompt_source=manual")
    if source not in {"manual", "ruler_qa_hotpot"}:
        raise ValueError(f"Unsupported prompt_source: {source}")
    return cfg


def _repeat_prompt_to_min_tokens(
    tokenizer: Any,
    prompt: str,
    min_tokens: int,
    max_tokens: int,
) -> str:
    if min_tokens <= 0:
        return prompt

    text = prompt.strip()
    if not text:
        text = "KV cache quantization helps reduce memory pressure in long-context decoding."

    pieces = [text]
    while True:
        joined = "\n".join(pieces)
        n_tokens = len(tokenizer(joined, add_special_tokens=False)["input_ids"])
        if n_tokens >= min_tokens or n_tokens >= max_tokens:
            return joined
        pieces.append(text)


def main() -> None:
    args = parse_args()
    logger = get_logger("collect_kv_stats")
    cfg = _load_config(args.config)

    seed = int(cfg.get("seed", 42))
    set_seed(seed)

    model_id = cfg["model"]
    hf_name = resolve_model_name(model_id)
    alias = resolve_model_alias(model_id)
    out_dir = ensure_dir(Path(args.output_root) / alias)
    fig_dir = ensure_dir(out_dir / "figures")

    logger.info("Loading model=%s", model_id)
    tokenizer, model, device = load_tokenizer_and_model(
        model_id,
        dtype=cfg.get("dtype", "bfloat16"),
        device=cfg.get("device", "cuda"),
        trust_remote_code=bool(cfg.get("trust_remote_code", False)),
        tokenizer_kwargs=cfg.get("tokenizer_kwargs", {}),
    )

    prompts: List[str]
    max_length = int(cfg.get("max_length", 512))
    selected_layers: List[int] = [int(x) for x in cfg["selected_layers"]]
    selected_heads: List[int] = [int(x) for x in cfg["selected_heads"]]
    prompt_source = cfg.get("prompt_source", "manual")

    # Backward-compatible with older config key `save_heatmap_tokens`.
    save_abs_tokens = int(cfg.get("save_abs_tokens", cfg.get("save_heatmap_tokens", 256)))

    if prompt_source == "ruler_qa_hotpot":
        prompts = load_ruler_hotpot_inputs(
            pretrained=hf_name,
            max_seq_length=max_length,
            num_samples=int(cfg.get("ruler_num_samples", 4)),
            tokens_to_generate=int(cfg.get("ruler_tokens_to_generate", 32)),
        )
    else:
        prompts = cfg["prompts"]

    results: Dict[str, Any] = {
        "meta": {
            "timestamp": dt.datetime.now().isoformat(),
            "model": model_id,
            "alias": alias,
            "device": device,
            "dtype": cfg.get("dtype", "bfloat16"),
            "max_length": max_length,
            "selected_layers": selected_layers,
            "selected_heads": selected_heads,
            "save_abs_tokens": save_abs_tokens,
            "prompt_source": prompt_source,
            "prompt_count": len(prompts),
        },
        "abs_samples": [],
        "layer_global": [],
    }

    with torch.no_grad():
        for prompt_idx, prompt in enumerate(tqdm(prompts, desc="Prompts")):
            target_prompt_tokens = min(save_abs_tokens, max_length)
            prompt_text = _repeat_prompt_to_min_tokens(
                tokenizer=tokenizer,
                prompt=prompt,
                min_tokens=target_prompt_tokens,
                max_tokens=max_length,
            )
            encoded = tokenizer(
                prompt_text,
                return_tensors="pt",
                truncation=True,
                max_length=max_length,
            )
            encoded = {k: v.to(device) for k, v in encoded.items()}
            seq_len = int(encoded["input_ids"].shape[1])

            outputs = model(**encoded, use_cache=True)
            past_key_values = to_legacy_past_key_values(outputs.past_key_values)

            if not past_key_values:
                raise RuntimeError("Model returned empty past_key_values. use_cache pipeline failed.")

            num_layers = len(past_key_values)
            valid_layers = [l for l in selected_layers if 0 <= l < num_layers]
            if not valid_layers:
                raise ValueError(
                    f"No valid selected layers from {selected_layers}; model has {num_layers} layers."
                )

            for layer_idx in valid_layers:
                k_raw, v_raw = past_key_values[layer_idx][:2]
                k, v = normalize_kv_pair(k_raw, v_raw, seq_len_hint=seq_len)

                # Save abs-value samples for requested heads (for 3D plotting).
                num_heads = int(k.shape[1])
                head_list = head_indices_to_use(num_heads=num_heads, selected_heads=selected_heads)
                if not head_list:
                    head_list = [0]

                token_cut = min(save_abs_tokens, int(k.shape[2]))

                for h in head_list:
                    k_abs = k[0, h, :token_cut, :].abs().transpose(0, 1).detach().cpu().float().numpy()
                    v_abs = v[0, h, :token_cut, :].abs().transpose(0, 1).detach().cpu().float().numpy()

                    results["abs_samples"].append(
                        {
                            "prompt_idx": prompt_idx,
                            "layer": layer_idx,
                            "head": h,
                            "token_count": token_cut,
                            "channel_count": int(k_abs.shape[0]),
                            "k_abs_channel_token": [safe_float_list(row) for row in k_abs],
                            "v_abs_channel_token": [safe_float_list(row) for row in v_abs],
                        }
                    )

                # Outlier-only metrics.
                k_metrics = layer_outlier_metrics(k)
                v_metrics = layer_outlier_metrics(v)
                results["layer_global"].append(
                    {
                        "prompt_idx": prompt_idx,
                        "layer": layer_idx,
                        "k": k_metrics,
                        "v": v_metrics,
                    }
                )

    stats_path = out_dir / "stats.json"
    save_json(stats_path, results)
    logger.info("Saved stats: %s", stats_path)
    logger.info("Figures will be written into: %s", fig_dir)


if __name__ == "__main__":
    main()
