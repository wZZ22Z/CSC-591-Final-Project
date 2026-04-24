from __future__ import annotations

from typing import List

from datasets import load_dataset
from transformers import AutoTokenizer


RULER_QA_TEMPLATE = (
    "Answer the question based on the given documents. "
    "Only give me the answer and do not output any other words.\n\n"
    "The following are given documents.\n\n"
    "{context}\n\n"
    "Answer the question based on the given documents. "
    "Only give me the answer and do not output any other words.\n\n"
    "Question: {query}"
)
DOCUMENT_PROMPT = "Document {i}:\n{document}"


def _to_context_text(example: dict) -> str:
    ctx = example.get("context", {})
    titles = ctx.get("title", [])
    sentences = ctx.get("sentences", [])
    docs = []
    for i, (title, sent_list) in enumerate(zip(titles, sentences), start=1):
        body = "".join(sent_list) if isinstance(sent_list, list) else str(sent_list)
        docs.append(DOCUMENT_PROMPT.format(i=i, document=f"{title}\n{body}"))
    return "\n\n".join(docs)


def _truncate_to_token_budget(
    tokenizer: AutoTokenizer,
    text: str,
    max_input_tokens: int,
) -> str:
    if max_input_tokens <= 0:
        return text
    ids = tokenizer(text, add_special_tokens=False)["input_ids"]
    if len(ids) <= max_input_tokens:
        return text
    clipped = ids[:max_input_tokens]
    return tokenizer.decode(clipped, skip_special_tokens=True)


def load_ruler_hotpot_inputs(
    pretrained: str,
    max_seq_length: int,
    num_samples: int,
    tokens_to_generate: int = 32,
) -> List[str]:
    """
    Build RULER-style HotpotQA prompts without lm_eval's heavy QA sampling loop.
    """
    if num_samples <= 0:
        raise ValueError(f"num_samples must be >= 1, got {num_samples}")
    if max_seq_length <= 0:
        raise ValueError(f"max_seq_length must be >= 1, got {max_seq_length}")

    max_input_tokens = max(1, max_seq_length - max(1, tokens_to_generate))
    tokenizer = AutoTokenizer.from_pretrained(pretrained, trust_remote_code=True)

    ds = None
    last_err = None
    for dataset_name in ("hotpotqa/hotpot_qa", "hotpot_qa"):
        try:
            ds = load_dataset(
                dataset_name,
                "distractor",
                split=f"validation[:{num_samples}]",
            )
            break
        except Exception as e:
            last_err = e
    if ds is None:
        raise RuntimeError(
            "Failed to load HotpotQA dataset from Hugging Face. "
            "Tried: hotpotqa/hotpot_qa and hotpot_qa."
        ) from last_err

    prompts: List[str] = []
    for ex in ds:
        context_text = _to_context_text(ex)
        query = str(ex.get("question", ""))
        prompt = RULER_QA_TEMPLATE.format(context=context_text, query=query)
        prompt = _truncate_to_token_budget(
            tokenizer=tokenizer,
            text=prompt,
            max_input_tokens=max_input_tokens,
        )
        prompts.append(prompt)

    if not prompts:
        raise RuntimeError("Loaded HotpotQA dataset returned no prompts.")
    return prompts

