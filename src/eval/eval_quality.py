from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import torch
from tqdm import tqdm

from src.analysis.common import to_legacy_past_key_values
from src.quant.kv_cache_wrapper import QuantizedCacheStepper
from src.quant.kv_quantizer import AsymmetricKVQuantizer, KVQuantConfig
from src.utils.config import load_yaml, resolve_model_alias, resolve_model_name
from src.utils.io import ensure_dir
from src.utils.logging import get_logger
from src.utils.model_loader import load_tokenizer_and_model
from src.utils.ruler_data import load_ruler_hotpot_inputs
from src.utils.seed import set_seed


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate quality under asymmetric KV quantization.")
    p.add_argument("--config", type=str, required=True, help="Path to quant YAML config")
    p.add_argument("--output-root", type=str, default="outputs/quant_eval", help="Output root")
    return p.parse_args()


def _repeat_text_to_tokens(tokenizer: Any, base_text: str, min_tokens: int) -> str:
    text = base_text.strip()
    if not text:
        text = "The quick brown fox jumps over the lazy dog."

    pieces = [text]
    while True:
        joined = "\n".join(pieces)
        n_tokens = len(tokenizer(joined, add_special_tokens=False)["input_ids"])
        if n_tokens >= min_tokens:
            return joined
        pieces.append(text)


def _build_quantizer(entry: Dict[str, Any]) -> Optional[AsymmetricKVQuantizer]:
    if entry.get("name", "").lower() == "baseline":
        return None
    return AsymmetricKVQuantizer(
        KVQuantConfig(
            k_bits=int(entry["k_bits"]),
            v_bits=int(entry["v_bits"]),
            k_granularity=entry.get("k_granularity", "per_channel"),
            v_granularity=entry.get("v_granularity", "per_token"),
            clip_percentile=entry.get("clip_percentile", None),
            outlier_guard_factor=float(entry.get("outlier_guard_factor", 0.0)),
            quant_mode=entry.get("quant_mode", "symmetric"),
        )
    )


@torch.no_grad()
def _eval_next_token_loss(
    model: Any,
    tokenizer: Any,
    text: str,
    context_len: int,
    eval_horizon: int,
    device: str,
    quantizer: Optional[AsymmetricKVQuantizer],
) -> Tuple[float, int]:
    if eval_horizon <= 0:
        raise ValueError("eval_horizon must be >= 1")

    target_total = context_len + eval_horizon
    long_text = _repeat_text_to_tokens(tokenizer, text, min_tokens=target_total + 2)
    ids = tokenizer(long_text, return_tensors="pt", add_special_tokens=False)["input_ids"][0]

    if ids.numel() < target_total + 1:
        return 0.0, 0

    ids = ids[: target_total + 1]
    prefill_ids = ids[:context_len].unsqueeze(0).to(device)
    future = ids[context_len : context_len + eval_horizon + 1].to(device)

    outputs = model(input_ids=prefill_ids, use_cache=True)
    logits_last = outputs.logits[:, -1, :]  # predicts future[0]

    past = to_legacy_past_key_values(outputs.past_key_values)
    if quantizer is not None:
        past = quantizer.quantize_past_key_values_incremental(
            new_past_key_values=past,
            prev_quantized_past_key_values=None,
        )

    total_nll = torch.nn.functional.cross_entropy(
        logits_last,
        future[0].unsqueeze(0),
        reduction="sum",
    ).item()
    count = 1

    stepper = QuantizedCacheStepper(model=model, quantizer=quantizer)

    # We already scored future[0] from prefill logits, so run eval_horizon-1 decode steps.
    for i in range(eval_horizon - 1):
        # Input token is future[i], logits predict future[i+1]
        token_in = future[i].view(1, 1)
        out = stepper.step(input_ids=token_in, past_key_values=past, use_cache=True)
        past = out.past_key_values

        logits = out.logits[:, -1, :]
        target = future[i + 1].unsqueeze(0)
        total_nll += torch.nn.functional.cross_entropy(logits, target, reduction="sum").item()
        count += 1

    return total_nll, count


def main() -> None:
    args = parse_args()
    logger = get_logger("eval_quality")

    cfg = load_yaml(args.config)
    seed = int(cfg.get("seed", 42))
    set_seed(seed)

    model_id = cfg["model"]
    hf_name = resolve_model_name(model_id)
    alias = resolve_model_alias(model_id)
    out_dir = ensure_dir(Path(args.output_root) / alias / "quality")

    tokenizer, model, device = load_tokenizer_and_model(
        model_id,
        dtype=cfg.get("dtype", "bfloat16"),
        device=cfg.get("device", "cuda"),
        trust_remote_code=bool(cfg.get("trust_remote_code", False)),
        tokenizer_kwargs=cfg.get("tokenizer_kwargs", {}),
    )

    contexts: List[int] = [int(x) for x in cfg.get("context_lengths", [512, 1024, 2048, 4096])]
    eval_horizon = int(cfg.get("eval_horizon", 32))
    eval_text_source = cfg.get("eval_text_source", "manual")
    if eval_text_source == "ruler_qa_hotpot":
        # Make base prompt long enough for prefill+decode rollout.
        target_seq = max(contexts) + eval_horizon + 1
        eval_texts = load_ruler_hotpot_inputs(
            pretrained=hf_name,
            max_seq_length=target_seq,
            num_samples=int(cfg.get("eval_num_samples", 4)),
            tokens_to_generate=int(cfg.get("ruler_tokens_to_generate", 32)),
        )
    elif eval_text_source == "manual":
        eval_texts = cfg.get("eval_texts", [])
    else:
        raise ValueError(f"Unsupported eval_text_source: {eval_text_source}")
    if not eval_texts:
        raise ValueError("No eval texts available. Check eval_text_source configuration.")

    quant_settings: List[Dict[str, Any]] = cfg.get("quant_settings", [])
    if not quant_settings:
        raise ValueError("Config must provide quant_settings")

    rows: List[Dict[str, Any]] = []

    for qcfg in quant_settings:
        qname = qcfg["name"]
        quantizer = _build_quantizer(qcfg)

        for ctx_len in contexts:
            nll_sum = 0.0
            token_count = 0

            for text in tqdm(eval_texts, desc=f"{qname} ctx={ctx_len}"):
                nll, n = _eval_next_token_loss(
                    model=model,
                    tokenizer=tokenizer,
                    text=text,
                    context_len=ctx_len,
                    eval_horizon=eval_horizon,
                    device=device,
                    quantizer=quantizer,
                )
                nll_sum += nll
                token_count += n

            if token_count == 0:
                avg_nll = float("nan")
                ppl = float("nan")
            else:
                avg_nll = nll_sum / token_count
                ppl = math.exp(min(20.0, avg_nll))

            row = {
                "model": model_id,
                "config": qname,
                "context_len": ctx_len,
                "avg_nll": avg_nll,
                "perplexity": ppl,
                "tokens_evaluated": token_count,
                "eval_horizon": eval_horizon,
                "k_bits": int(qcfg.get("k_bits", 16)),
                "v_bits": int(qcfg.get("v_bits", 16)),
                "k_granularity": qcfg.get("k_granularity", "none"),
                "v_granularity": qcfg.get("v_granularity", "none"),
            }
            rows.append(row)
            logger.info("%s | ctx=%d | nll=%.4f | ppl=%.4f", qname, ctx_len, avg_nll, ppl)

    # Save JSON and CSV.
    json_path = out_dir / "quality_results.json"
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2)

    csv_path = out_dir / "quality_results.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    # Plot PPL vs context length.
    configs = sorted({r["config"] for r in rows})
    fig, ax = plt.subplots(1, 1, figsize=(8, 4.8), constrained_layout=True)
    for cfg_name in configs:
        sub = sorted([r for r in rows if r["config"] == cfg_name], key=lambda x: x["context_len"])
        xs = [r["context_len"] for r in sub]
        ys = [r["perplexity"] for r in sub]
        ax.plot(xs, ys, marker="o", label=cfg_name)

    ax.set_title(f"{alias} | Perplexity vs Context Length")
    ax.set_xlabel("Context length")
    ax.set_ylabel("Perplexity (lower is better)")
    ax.legend()
    fig.savefig(out_dir / "quality_vs_context.png", dpi=180)
    plt.close(fig)

    logger.info("Saved quality results to %s", out_dir)


if __name__ == "__main__":
    main()
