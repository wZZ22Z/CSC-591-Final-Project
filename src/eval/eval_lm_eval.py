from __future__ import annotations

import argparse
import csv
import json
from functools import cache
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import requests
import torch
from lm_eval import evaluator
from lm_eval.tasks import TaskManager

from src.eval.lm_eval_quant_hf import KVQuantizedHFLM
from src.quant.kv_quantizer import AsymmetricKVQuantizer, KVQuantConfig
from src.utils.config import load_yaml, resolve_model_alias, resolve_model_name
from src.utils.io import ensure_dir, save_text
from src.utils.logging import get_logger
from src.utils.model_loader import load_tokenizer_and_model
from src.utils.seed import set_seed


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run lm_eval benchmark with optional KV quantization.")
    p.add_argument("--config", type=str, required=True, help="Path to quant YAML config")
    p.add_argument("--output-root", type=str, default="outputs/quant_eval", help="Output root")
    return p.parse_args()


def _json_default(obj: Any) -> Any:
    if callable(obj):
        name = getattr(obj, "__qualname__", getattr(obj, "__name__", type(obj).__name__))
        return f"<callable:{name}>"
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, set):
        return sorted(obj)
    if hasattr(obj, "item") and callable(getattr(obj, "item")):
        try:
            return obj.item()
        except Exception:
            pass
    return str(obj)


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


def _patch_ruler_hotpot_runtime(lm_cfg: Dict[str, Any], limit: Any) -> None:
    tasks = lm_cfg.get("tasks", [])
    if isinstance(tasks, str):
        tasks = [tasks]
    if not any(str(t).startswith("ruler") for t in tasks):
        return

    try:
        from lm_eval.tasks.ruler import qa_utils as ruler_qa_utils
    except Exception:
        return

    # 1) Avoid hanging network calls (default RULER util has no timeout).
    @cache
    def _download_json_with_timeout(url: str) -> dict:
        resp = requests.get(url, timeout=float(lm_cfg.get("ruler_http_timeout_sec", 60)))
        resp.raise_for_status()
        return resp.json()

    ruler_qa_utils.download_json = _download_json_with_timeout

    # 2) Cap synthetic QA sampling size to avoid long "Generating QA Samples" stalls.
    max_samples = int(lm_cfg.get("ruler_num_samples", limit if limit else 64))
    original_generate_samples = ruler_qa_utils.generate_samples

    def _generate_samples_capped(*args: Any, **kwargs: Any) -> Any:
        requested = int(kwargs.get("num_samples", 500))
        kwargs["num_samples"] = min(requested, max_samples)
        return original_generate_samples(*args, **kwargs)

    ruler_qa_utils.generate_samples = _generate_samples_capped


def _build_task_metadata(
    lm_cfg: Dict[str, Any], tasks: List[str], tokenizer: Any, hf_name: str
) -> Dict[str, Any]:
    metadata = dict(lm_cfg.get("metadata") or {})
    if any(str(t).startswith("ruler") for t in tasks):
        tokenizer_name = getattr(tokenizer, "name_or_path", None)
        if isinstance(tokenizer_name, str) and tokenizer_name:
            metadata.setdefault("tokenizer", tokenizer_name)
        metadata.setdefault("pretrained", hf_name)
    return metadata


def _iter_numeric_metrics(result_dict: Dict[str, Any]) -> List[Tuple[str, str, float]]:
    rows: List[Tuple[str, str, float]] = []
    for task_name, metrics in result_dict.items():
        if not isinstance(metrics, dict):
            continue
        for metric_name, value in metrics.items():
            if isinstance(value, (int, float)):
                rows.append((task_name, metric_name, float(value)))
    return rows


def _select_primary_metric(metrics: Dict[str, float]) -> Tuple[str, float]:
    preferred = [
        "acc_norm,none",
        "acc,none",
        "exact_match,none",
        "f1,none",
        "perplexity,none",
    ]
    for name in preferred:
        if name in metrics:
            return name, metrics[name]

    for k, v in metrics.items():
        if not k.endswith("_stderr,none"):
            return k, v

    k, v = next(iter(metrics.items()))
    return k, v


def main() -> None:
    args = parse_args()
    logger = get_logger("eval_lm_eval")

    cfg = load_yaml(args.config)
    seed = int(cfg.get("seed", 42))
    set_seed(seed)

    lm_cfg: Dict[str, Any] = cfg.get("lm_eval", {})
    if not bool(lm_cfg.get("enabled", True)):
        logger.info("lm_eval is disabled in config: %s", args.config)
        return

    model_id = cfg["model"]
    alias = resolve_model_alias(model_id)
    hf_name = resolve_model_name(model_id)
    out_dir = ensure_dir(Path(args.output_root) / alias / "lm_eval")

    tasks: List[str] = lm_cfg.get("tasks", ["ruler_qa_hotpot"])
    if not tasks:
        raise ValueError("lm_eval.tasks must be non-empty")

    limit = lm_cfg.get("limit", 64)
    num_fewshot = int(lm_cfg.get("num_fewshot", 0))
    batch_size = int(lm_cfg.get("batch_size", 1))
    apply_chat_template = bool(lm_cfg.get("apply_chat_template", False))
    log_samples = bool(lm_cfg.get("log_samples", False))
    _patch_ruler_hotpot_runtime(lm_cfg=lm_cfg, limit=limit)

    logger.info("Loading model/tokenizer for lm_eval backend: %s", model_id)
    tokenizer, model, device = load_tokenizer_and_model(
        model_id,
        dtype=cfg.get("dtype", "bfloat16"),
        device=cfg.get("device", "cuda"),
        trust_remote_code=bool(cfg.get("trust_remote_code", False)),
        tokenizer_kwargs=cfg.get("tokenizer_kwargs", {}),
    )

    lm = KVQuantizedHFLM(
        pretrained=model,
        tokenizer=tokenizer,
        backend="causal",
        trust_remote_code=bool(cfg.get("trust_remote_code", False)),
        batch_size=batch_size,
        device=device,
    )

    quant_settings: List[Dict[str, Any]] = cfg.get("quant_settings", [])
    if not quant_settings:
        raise ValueError("Config must provide quant_settings")

    task_manager = TaskManager(
        "INFO",
        metadata=_build_task_metadata(
            lm_cfg=lm_cfg,
            tasks=tasks,
            tokenizer=tokenizer,
            hf_name=hf_name,
        ),
    )

    metric_rows: List[Dict[str, Any]] = []
    summary_lines = [
        f"# lm_eval Benchmark Summary ({alias})",
        "",
        f"- model: `{hf_name}`",
        f"- tasks: {tasks}",
        f"- limit: {limit}",
        f"- num_fewshot: {num_fewshot}",
        f"- batch_size: {batch_size}",
        f"- apply_chat_template: {apply_chat_template}",
        "",
    ]

    for qcfg in quant_settings:
        cfg_name = qcfg["name"]
        quantizer = _build_quantizer(qcfg)
        lm.set_kv_quantizer(quantizer)

        logger.info("Running lm_eval for config=%s", cfg_name)
        result = evaluator.simple_evaluate(
            model=lm,
            tasks=tasks,
            num_fewshot=num_fewshot,
            batch_size=batch_size,
            limit=limit,
            task_manager=task_manager,
            apply_chat_template=apply_chat_template,
            log_samples=log_samples,
            random_seed=seed,
            numpy_random_seed=seed,
            torch_random_seed=seed,
            fewshot_random_seed=seed,
        )

        raw_path = out_dir / f"lm_eval_raw_{cfg_name}.json"
        with raw_path.open("w", encoding="utf-8") as f:
            json.dump(result, f, indent=2, default=_json_default)

        results_map = result.get("results", {})
        for task_name, metric_name, value in _iter_numeric_metrics(results_map):
            metric_rows.append(
                {
                    "model": model_id,
                    "config": cfg_name,
                    "task": task_name,
                    "metric": metric_name,
                    "value": value,
                    "k_bits": int(qcfg.get("k_bits", 16)),
                    "v_bits": int(qcfg.get("v_bits", 16)),
                    "k_granularity": qcfg.get("k_granularity", "none"),
                    "v_granularity": qcfg.get("v_granularity", "none"),
                }
            )

        summary_lines.append(f"## {cfg_name}")
        for task_name, metrics in results_map.items():
            numeric = {k: float(v) for k, v in metrics.items() if isinstance(v, (int, float))}
            if not numeric:
                continue
            m_name, m_val = _select_primary_metric(numeric)
            summary_lines.append(f"- {task_name}: {m_name}={m_val:.4f}")
        summary_lines.append("")

    if not metric_rows:
        raise RuntimeError("lm_eval produced no numeric metrics")

    csv_path = out_dir / "lm_eval_metrics.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(metric_rows[0].keys()))
        writer.writeheader()
        writer.writerows(metric_rows)

    save_text(out_dir / "lm_eval_summary.md", "\n".join(summary_lines) + "\n")
    logger.info("Saved lm_eval outputs to %s", out_dir)

    # Explicitly free memory for long follow-up runs in the same process.
    del lm
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
