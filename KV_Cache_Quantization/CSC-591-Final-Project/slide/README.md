# Slide Package

Use `CSC591_Final_Project_KV_Cache_Quantization.pptx` as the project highlight slide deck.

Contents:

- `CSC591_Final_Project_KV_Cache_Quantization.pptx`: PowerPoint slide deck, generated directly as PPTX.
- `generate_pptx.py`: script used to generate the PPTX.
- `slides.md`: editable Markdown outline.
- `figures/`: PNG figures used in the deck, including K outlier visualizations for Qwen3-8B and Llama-3.1-8B.
- `tables/`: source CSVs for reported metrics.
- `configs/`: key configs and one-step scripts used for the final runs.
- `result_source.md`: detailed result summary copied from the experiment directory.

Main commands referenced in the deck:

```bash
cd /home/zwang269/KV_Cache_Quantization/CSC-591-Final-Project/kv_asym_project
bash run_kivi_eval.sh --model all
bash run_layerwise_granularity_acc_25.sh
bash run_headwise_acc_25.sh
```
