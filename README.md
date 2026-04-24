# Asymmetric Bit Allocation for K and V in KV Cache Quantization

This repository is a runnable CSC 591 research prototype with three stages:

1. Reproduce the KIVI-style outlier observation:
   - K shows stronger channel-wise outliers.
   - K is better matched with per-channel quantization.
   - V is better matched with per-token quantization.
2. Implement controlled asymmetric KV fake-quant simulation:
   - K2/V2, K4/V2, K2/V4, K4/V4
   - Fixed granularity: K per-channel, V per-token
3. Evaluate quality, memory, context-length sensitivity, and lm_eval benchmarks.

## Supported Models
- `Qwen/Qwen3-8B` (alias `qwen3_8b`)
- `meta-llama/Llama-3.1-8B-Instruct` (alias `llama3_1_8b`)

## Project Layout
- `configs/analysis/*.yaml`: stage-1 configs
- `configs/quant/*.yaml`: stage-2/3 configs
- `src/analysis/*`: KV collection + visualizations + summary
- `src/quant/*`: quantization primitives and cache wrapper
- `src/eval/*`: quality, memory, context scaling, and lm_eval eval
- `scripts/check_env.py`: dependency + hardware check
- `scripts/check_model_access.py`: HF model access check

## Setup
```bash
cd /home/zwang269/KV_Cache_Quantization/CSC-591-Final-Project/kv_asym_project
bash setup.sh
conda activate kv_asym_proj
```

If model access requires authentication:
```bash
# Option A: login once and use cached token
hf auth login

# Option B: set token explicitly for this shell
export HF_TOKEN=...
```

If `qwen3_8b` fails with "Transformers does not recognize this architecture", upgrade:
```bash
pip install --upgrade "transformers>=4.57.1" "huggingface-hub>=0.36.2"
```

## Run
All run scripts enforce CUDA (`--require-cuda`) and will fail fast instead of falling back to CPU.

Run a single model:
```bash
bash run_all.sh --model qwen3_8b
bash run_all.sh --model llama3_1_8b
```

Run both:
```bash
bash run_all.sh --model all
```

Run stages separately:
```bash
bash run_analysis.sh --model qwen3_8b
bash run_quant_eval.sh --model qwen3_8b
bash run_lm_eval.sh --model qwen3_8b
```

Run lm_eval only:
```bash
python -m src.eval.eval_lm_eval --config configs/quant/qwen3_8b_kv.yaml --output-root outputs/quant_eval
```

## Outputs
Stage-1:
- `outputs/analysis/<model_alias>/stats.json`
- `outputs/analysis/<model_alias>/figures/abs3d_*.png`
- `outputs/analysis/<model_alias>/summary.md`

Stage-3:
- `outputs/quant_eval/<model_alias>/quality/quality_results.{json,csv}`
- `outputs/quant_eval/<model_alias>/quality/quality_vs_context.png`
- `outputs/quant_eval/<model_alias>/memory/memory_table.csv`
- `outputs/quant_eval/<model_alias>/memory/memory_summary.md`
- `outputs/quant_eval/<model_alias>/context_scaling/*`
- `outputs/quant_eval/<model_alias>/lm_eval/lm_eval_raw_*.json`
- `outputs/quant_eval/<model_alias>/lm_eval/lm_eval_metrics.csv`
- `outputs/quant_eval/<model_alias>/lm_eval/lm_eval_summary.md`

## Notes and Caveats
- This is a fake-quant research prototype focused on correctness and fair comparison, not kernel-level optimization.
- Quantization is simulated by quantize-dequantize on KV cache before reuse.
- Quantization supports `quant_mode: symmetric` (default) and `quant_mode: asymmetric_minmax` (KIVI-style min-max approximation) in quant configs.
- Default workload is intentionally lightweight. Increase prompt count, layers, heads, and eval texts for stronger statistical evidence.
- If `Qwen/Qwen3-8B` compatibility changes, keep model aliasing intact and update only loader/tokenizer kwargs in configs.
