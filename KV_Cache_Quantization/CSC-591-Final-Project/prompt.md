参考代码路径：/home/zwang269/KV_Cache_Quantization/KIVI
实现代码路径：/home/zwang269/KV_Cache_Quantization/CSC-591-Final-Project.
You are a senior ML systems / LLM inference engineer. Build a complete, runnable research prototype for my CSC 591 final project.

Project title:
Asymmetric Bit Allocation for K and V in KV Cache Quantization

Goal:
Create a full experiment codebase that:
1. reproduces the key KIVI observation that K has stronger channel-wise outliers and is therefore better suited for per-channel quantization, while V is less channel-outlier-dominated and is better suited for per-token quantization, and
2. implements a controlled asymmetric KV quantization study that compares different K/V bit allocations under the same framework.

Important background:
- KIVI explicitly argues that key cache should be quantized per-channel and value cache per-token because keys exhibit larger outliers in some channels, while values do not show the same pattern. The official KIVI repository and the Hugging Face KV cache quantization writeup both state this clearly. :contentReference[oaicite:0]{index=0}
- The project must support Qwen3-8B and Meta-Llama-3-8B as the target models. Qwen3-8B derivatives on Hugging Face identify Qwen/Qwen3-8B as a base model, and Meta-Llama-3-8B has an official Hugging Face model card. :contentReference[oaicite:1]{index=1}

Use the following exact requirements.

==================================================
1. MODELS TO SUPPORT
==================================================

The codebase must support:
- Qwen/Qwen3-8B
- meta-llama/Meta-Llama-3-8B

Requirements:
- make the model choice configurable from command line and config files
- default to Hugging Face Transformers loading
- if Qwen/Qwen3-8B access or compatibility becomes an issue, document the fallback procedure clearly in README, but keep the code structured for these two target models
- do not silently replace them with other 7B/8B models

==================================================
2. STAGE ONE: REPRODUCE THE KEY KIVI OBSERVATION
==================================================

Before quantization experiments, first implement analysis scripts that reproduce the KIVI-style conclusion:
- K has stronger channel-wise outliers
- K should be quantized per-channel
- V is relatively better suited to per-token quantization

Assume KV tensors are normalized to:
- K: [batch, kv_heads, seq_len, head_dim]
- V: [batch, kv_heads, seq_len, head_dim]

If a model uses a different internal layout, convert it into this format before analysis.

------------------------------------------
2.1 Data collection
------------------------------------------

For each model:
- run a small set of prompts through prefilling
- extract K and V tensors for selected layers and KV heads
- save raw statistics for later plotting

------------------------------------------
2.2 Required visualizations
------------------------------------------

A. Heatmap for a single layer and single KV head
For both K and V:
- x-axis: token position
- y-axis: channel dimension
- color: abs(value)

This should produce a heatmap showing token-vs-channel magnitude patterns.

Requirements:
- generate the same type of plot for K and V for comparison
- include model name, layer id, kv head id, and tensor type in the title
- save as PNG

B. Channel-aggregated outlier plots
For a selected layer:
- aggregate over token dimension using statistics such as:
  - max(abs(x), dim=token)
  - mean(abs(x), dim=token)
  - std(abs(x), dim=token)

Plot channel index versus aggregated magnitude.

Requirements:
- compare K and V in the same figure
- support plotting a specific head
- support plotting an average across all heads in the layer

C. Layer-wise global statistics
For each layer, compute one or more metrics that reflect channel outlier behavior, such as:
- max channel magnitude / median channel magnitude
- top-1% channel magnitude / average channel magnitude
- heavy-tail proxy
- max-over-mean channel ratio

Requirements:
- produce layer-wise curves for K and V
- use these to support the claim that K is more channel-outlier-heavy than V

------------------------------------------
2.3 Structured outputs
------------------------------------------

Save outputs in a structure like:
outputs/analysis/<model_name>/figures/...
outputs/analysis/<model_name>/stats.json
outputs/analysis/<model_name>/summary.md

The summary.md should be auto-generated and include:
- observed patterns
- which layers/heads show the strongest behavior
- K vs V comparison
- whether the results support the statement:
  “K is better suited for per-channel quantization, V is better suited for per-token quantization.”

==================================================
3. STAGE TWO: IMPLEMENT A CONTROLLED ASYMMETRIC KV QUANTIZATION FRAMEWORK
==================================================

Implement a simple, modular, research-prototype KV quantization framework for fair comparison.

Do not focus on CUDA kernels or deployment-grade optimization.
Focus on correctness, fairness, and reproducibility.

------------------------------------------
3.1 Required configurations
------------------------------------------

Support exactly these core settings:
- K2/V2
- K4/V2
- K2/V4
- K4/V4

Quantization granularity must be fixed as:
- K: per-channel quantization
- V: per-token quantization

This means:
- K scale parameters are computed per channel
- V scale parameters are computed per token

------------------------------------------
3.2 Recommended implementation style
------------------------------------------

Implement a fake-quant / simulation pipeline:
- take original K/V
- quantize
- dequantize
- use reconstructed K' and V' for attention / generation

Requirements:
- minimize invasive edits to Hugging Face code
- prefer hooks, wrappers, cache managers, or modular monkey-patching
- no custom CUDA kernels required
- code structure should still make future extension easy if I later want real packed storage

------------------------------------------
3.3 Quantization details
------------------------------------------

Implement at least:
- n_bits in {2, 4}
- symmetric linear uniform quantization
- scale computation
- clamp / rounding
- robustness against extreme outliers so a single extreme value does not completely destroy scale quality

Optional:
- percentile clipping as a configurable option, default OFF

==================================================
4. STAGE THREE: EXPERIMENTS AND EVALUATION
==================================================

Build a small but complete experiment pipeline.

------------------------------------------
4.1 Quality evaluation
------------------------------------------

For each model and each configuration:
- baseline fp16 or bf16 KV
- K2/V2
- K4/V2
- K2/V4
- K4/V4

Evaluate using a lightweight but meaningful setup. Use one or more of:
- perplexity
- next-token loss
- short generation quality comparison
- long-context prompt stability comparison

Requirements:
- provide a small default evaluation set that runs quickly
- provide an easy path to scale up later

------------------------------------------
4.2 Memory estimation
------------------------------------------

For each configuration, report theoretical KV cache memory:
- baseline
- K2/V2
- K4/V2
- K2/V4
- K4/V4

Requirements:
- clearly write the formula
- output a summary table

------------------------------------------
4.3 Context length sensitivity
------------------------------------------

Support multiple context lengths, at minimum:
- 512
- 1024
- 2048
- 4096

If possible, allow extension to larger lengths.

Output:
- quality metric versus context length
- figures showing whether asymmetric allocation becomes more beneficial as context length increases

==================================================
5. ENGINEERING REQUIREMENTS
==================================================

Generate a complete codebase, not pseudocode.

Recommended structure:
kv_asym_project/
  README.md
  environment.yml
  setup.sh
  run_all.sh
  run_analysis.sh
  run_quant_eval.sh
  configs/
    analysis/
      qwen3_8b.yaml
      llama3_8b.yaml
    quant/
      qwen3_8b_kv.yaml
      llama3_8b_kv.yaml
  src/
    analysis/
      collect_kv_stats.py
      plot_heatmaps.py
      summarize_stats.py
    quant/
      quant_utils.py
      kv_quantizer.py
      kv_cache_wrapper.py
    eval/
      eval_quality.py
      eval_memory.py
      eval_context_scaling.py
    utils/
      io.py
      seed.py
      logging.py
  outputs/
  scripts/

You may improve this structure, but it must remain clean and easy to use.

Code requirements:
- Python 3.10+
- runnable code
- clear command-line interfaces
- minimal obscure dependencies
- useful comments
- good error messages
- default single-GPU execution
- target roughly A5000 24GB class hardware

==================================================
6. ENVIRONMENT AND ONE-COMMAND EXECUTION
==================================================

You must generate:
- environment.yml
- setup.sh
- run_all.sh
- run_analysis.sh
- run_quant_eval.sh

------------------------------------------
6.1 environment.yml and setup.sh
------------------------------------------

The environment setup must:
- create a conda environment
- install torch, transformers, accelerate, datasets, matplotlib, seaborn, pandas, numpy, scipy, pyyaml, tqdm
- document CUDA compatibility recommendations
- pin package versions if necessary
- explain model access if Hugging Face token is required, including:
  export HF_TOKEN=...
  huggingface-cli login

------------------------------------------
6.2 run_all.sh
------------------------------------------

This must perform, in order:
1. environment check
2. model access / availability check
3. K/V outlier analysis
4. plot generation and summary generation
5. lightweight asymmetric quantization evaluation
6. print the final output directory

It must support:
- bash run_all.sh --model qwen3_8b
- bash run_all.sh --model llama3_8b
- bash run_all.sh --model all

------------------------------------------
6.3 separate scripts
------------------------------------------

Also provide:
- bash run_analysis.sh --model qwen3_8b
- bash run_quant_eval.sh --model qwen3_8b

==================================================
7. DEFAULT EXPERIMENT SETTINGS
==================================================

Choose a conservative default setup that is likely to run successfully:
- small prompt set
- a limited subset of layers and heads for visualization
- lightweight evaluation workload
- enough output figures and tables to support a CSC 591 final project report

But make all important parameters configurable.

==================================================
8. PRIORITY ORDER
==================================================

Priority order:
1. make the K/V outlier analysis fully runnable and trustworthy
2. then implement the asymmetric quantization study
3. only then add refinements

Do not spend time on fancy optimization before the core analysis works.

==================================================
9. FINAL OUTPUT FORMAT
==================================================

Organize your response into:
1. Project structure
2. Full source code
3. environment.yml
4. setup.sh
5. run_all.sh / run_analysis.sh / run_quant_eval.sh
6. README.md
7. How to run
8. Expected outputs
9. Potential caveats

Do not stop at design notes or pseudocode.
I need actual runnable code files, shell scripts, and configs.
Assume I will directly copy your output into files and run it on my machine.