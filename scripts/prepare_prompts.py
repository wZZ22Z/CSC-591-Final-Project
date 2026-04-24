from __future__ import annotations

import json
from pathlib import Path

DEFAULT_PROMPTS = [
    "Summarize the key differences between training-time quantization and inference-time quantization.",
    "Explain why long-context inference is challenging for memory-bound GPU workloads.",
    "Write a concise paragraph about how outliers affect linear quantization quality in transformer activations.",
    "Give a short technical note on grouped-query attention and its effect on KV cache size.",
]


def main() -> None:
    out = Path("outputs/default_prompts.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        json.dump(DEFAULT_PROMPTS, f, indent=2)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
