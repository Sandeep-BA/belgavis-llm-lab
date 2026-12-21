"""Lesson-3 data in, tokenised (prompt, completion) pairs out. Author: Sandeep Belgavi.

The training text is ChatML (the format Qwen2.5 uses): every message is
``<|im_start|>role\\ncontent<|im_end|>\\n``. The loss is computed on the assistant reply only,
so the model is not paid for copying the case back.
"""

from __future__ import annotations

from belgavi_llm.l03_data import clean, dedup, split, synth

IM_START, IM_END, EOT = "<|im_start|>", "<|im_end|>", "<|endoftext|>"
IGNORE = -100  # label value the loss skips


def lesson3_splits(rows: int = 2000, seed: int = 7) -> tuple[list[dict], list[dict], list[dict]]:
    """The lesson-3 pipeline: generate, clean, dedup, split by customer (no leakage)."""
    raw = synth.generate(rows, seed=seed)
    cleaned, _ = clean.clean(raw)
    uniq, _ = dedup.exact_dedup(cleaned)
    uniq, _ = dedup.near_dedup(uniq)
    return split.split_by_group(uniq, seed=1)


def load_splits(data_dir: str) -> tuple[list[dict], list[dict], list[dict]]:
    """train/validation/test JSONL as written by lesson 3's Python demo or Java DatasetBuilder."""
    from pathlib import Path

    from belgavi_llm.l03_data import jsonl

    d = Path(data_dir)
    return tuple(jsonl.read_jsonl(d / f"{n}.jsonl") for n in ("train", "validation", "test"))


def eval_prompts(test_rows: list[dict], n: int = 20) -> list[dict]:
    """The fixed comparison set: ``n`` test rows spread evenly over the rows sorted by id.
    Java's ``EvalPrompts.select`` does the same, so both languages grade the same questions."""
    rows = sorted(test_rows, key=lambda r: r["id"])
    if len(rows) <= n:
        return rows
    return [rows[(i * len(rows)) // n] for i in range(n)]


def render_prompt(messages: list[dict]) -> str:
    """Everything before the assistant's answer, ending with the open assistant turn."""
    body = "".join(f"{IM_START}{m['role']}\n{m['content']}{IM_END}\n" for m in messages)
    return body + f"{IM_START}assistant\n"


def split_row(row: dict) -> tuple[str, str]:
    """(prompt text, completion text) for one row; the last message is the target."""
    *context, answer = row["messages"]
    return render_prompt(context), answer["content"] + IM_END + "\n"


def encode(tokenizer, row: dict, max_len: int = 256) -> dict:
    """input_ids, attention_mask and labels (prompt tokens masked with -100)."""
    prompt, completion = split_row(row)
    p = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    c = tokenizer(completion, add_special_tokens=False)["input_ids"]
    ids = (p + c)[:max_len]
    labels = ([IGNORE] * len(p) + c)[:max_len]
    return {"input_ids": ids, "attention_mask": [1] * len(ids), "labels": labels}


def collate(batch: list[dict], pad_id: int):
    import torch

    n = max(len(b["input_ids"]) for b in batch)

    def pad(key: str, value: int):
        return torch.tensor([b[key] + [value] * (n - len(b[key])) for b in batch])

    return {"input_ids": pad("input_ids", pad_id), "attention_mask": pad("attention_mask", 0),
            "labels": pad("labels", IGNORE)}


def to_prompt_completion(rows: list[dict]) -> list[dict]:
    """TRL's conversational prompt-completion format (loss on the completion only)."""
    return [{"prompt": r["messages"][:-1], "completion": [r["messages"][-1]]} for r in rows]
