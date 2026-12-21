"""Greedy answers from a base or LoRA-tuned model. Author: Sandeep Belgavi."""

from __future__ import annotations

from pathlib import Path

from belgavi_llm.l04_lora import data


def answer(model, tok, messages: list[dict], max_new_tokens: int = 60) -> str:
    import torch

    ids = tok(data.render_prompt(messages), add_special_tokens=False, return_tensors="pt")
    ids = {k: v.to(model.device) for k, v in ids.items()}
    end = tok.convert_tokens_to_ids(data.IM_END)
    model.eval()
    with torch.no_grad():
        out = model.generate(**ids, max_new_tokens=max_new_tokens, do_sample=False,
                             eos_token_id=end, pad_token_id=tok.pad_token_id)
    return tok.decode(out[0][ids["input_ids"].shape[1]:].cpu(), skip_special_tokens=True).strip()


def load_pair(run_dir: str, base: str | None = None):
    """(tokenizer, PeftModel). ``base`` is a HF id; omitted for the offline run, which keeps its
    own base in ``<run_dir>/base``. Use ``with model.disable_adapter():`` to get base answers."""
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    d = Path(run_dir)
    base_path = base or str(d / "base")
    tok = AutoTokenizer.from_pretrained(d / "adapter")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(base_path, dtype="float32")
    return tok, PeftModel.from_pretrained(model, d / "adapter")


def accuracy(model, tok, rows: list[dict], tuned: bool) -> float:
    """Share of rows whose answer equals the reference reply (the replies are templated)."""
    from contextlib import nullcontext

    hits = 0
    for r in rows:
        ctx = nullcontext() if tuned else model.disable_adapter()
        with ctx:
            got = answer(model, tok, r["messages"][:-1])
        hits += got == r["messages"][-1]["content"]
    return hits / len(rows)
