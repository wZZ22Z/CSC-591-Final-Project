1. `cd /home/zwang269/KV_Cache_Quantization/CSC-591-Final-Project/kv_asym_project`
2. `bash setup.sh`
3. `conda activate kv_asym_proj`
4. `hf auth login`
5. `unset HF_TOKEN HUGGINGFACE_HUB_TOKEN` (optional, but recommended to avoid env-token overrides)
6. `python scripts/check_env.py --require-cuda`

Model access checks:
7. `python scripts/check_model_access.py --model qwen3_8b --trust-remote-code`
8. `python scripts/check_model_access.py --model llama3_1_8b --trust-remote-code`
9. `python scripts/check_model_access.py --model all --trust-remote-code`

Notes:
- `llama3_1_8b` maps to `meta-llama/Llama-3.1-8B-Instruct` in this repo.
- If step 8 fails with gated 403, request/confirm access for `meta-llama/Llama-3.1-8B-Instruct` on Hugging Face.
- Run scripts enforce CUDA and fail if GPU is unavailable (no CPU fallback).
- 3D K/V plots use discrete `bar3d` and sample up to `200` tokens and `200` channels.
- Analysis prompts and quant quality texts are sourced from RULER HotpotQA (`ruler_qa_hotpot`) instead of handwritten text.
- Quant eval sweeps `16` fake-quant settings per model:
  `(k_bits, v_bits) in {(2,2),(4,2),(2,4),(4,4)} x (k_granularity, v_granularity) in {(per_channel, per_token), (per_channel, per_channel), (per_token, per_channel), (per_token, per_token)}`, plus full-precision `baseline`.
- lm_eval benchmark task is set to `ruler_qa_hotpot` with `max_seq_lengths=[4096]`.
- To avoid long hangs in RULER QA sample generation, lm_eval runtime caps RULER Hotpot synthetic sampling by `lm_eval.ruler_num_samples` and applies HTTP timeout `lm_eval.ruler_http_timeout_sec`.

Run all scripts for `qwen3_8b`:
10. `python scripts/check_model_access.py --model qwen3_8b --trust-remote-code`
11. `bash run_analysis.sh --model qwen3_8b`
12. `bash run_quant_eval.sh --model qwen3_8b`
13. `bash run_lm_eval.sh --model qwen3_8b`
14. `bash run_all.sh --model qwen3_8b`

Useful output checks:
15. `ls -la outputs/analysis/qwen3_8b`
16. `ls -la outputs/quant_eval/qwen3_8b`
