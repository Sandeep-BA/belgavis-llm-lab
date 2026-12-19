"""LoRA on CPU: a plain PyTorch loop around a PEFT model, so every signal is visible.
Author: Sandeep Belgavi.

    python -m belgavi_llm.l04_lora.train_cpu --out runs/l04-cpu            # offline tiny model
    python -m belgavi_llm.l04_lora.train_cpu --model Qwen/Qwen2.5-0.5B-Instruct --max-rows 200 \\
        --epochs 1 --lr 2e-4 --out runs/l04-qwen      # real model: downloads ~1 GB, slower

Prints one JSON report and writes ``loss.csv`` and the adapter to ``--out`` (never commit it).
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

from belgavi_llm.l03_data import jsonl
from belgavi_llm.l04_lora import data, lora, tiny

OFFLINE = "offline-tiny"


def load_model(name: str, train_rows: list[dict], seed: int):
    """(tokenizer, base model). ``offline-tiny`` needs no network."""
    if name == OFFLINE:
        tok = tiny.build_tokenizer(train_rows)
        model = tiny.build_model(len(tok), seed)
        tiny.pretrain(model, tok, seed=seed)
        return tok, model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok, AutoModelForCausalLM.from_pretrained(name, dtype="float32")


def _batches(examples: list[dict], size: int, rng: random.Random | None, pad_id: int):
    idx = list(range(len(examples)))
    if rng:
        rng.shuffle(idx)
    for i in range(0, len(idx), size):
        yield data.collate([examples[j] for j in idx[i:i + size]], pad_id)


def evaluate(model, examples: list[dict], pad_id: int, batch_size: int = 32) -> float:
    """Mean loss per answer token."""
    import torch

    model.eval()
    total, count = 0.0, 0
    with torch.no_grad():
        for b in _batches(examples, batch_size, None, pad_id):
            out = model(**b)
            n = int((b["labels"][:, 1:] != data.IGNORE).sum())
            total += out.loss.item() * n
            count += n
    return total / max(count, 1)


def train(model_name: str = OFFLINE, out: str | None = None, rows: int = 2000, epochs: int = 15,
          batch_size: int = 16, lr: float = 3e-3, rank: int = 16, alpha: int | None = None,
          max_rows: int | None = None, max_len: int = 160, seed: int = 0,
          threads: int | None = None, targets: list[str] | None = None,
          data_dir: str | None = None) -> dict:
    import torch
    from peft import get_peft_model

    t0 = time.perf_counter()
    if threads:
        torch.set_num_threads(threads)
    random.seed(seed)
    tr_rows, va_rows, _ = data.load_splits(data_dir) if data_dir else data.lesson3_splits(rows)
    if max_rows:
        tr_rows, va_rows = tr_rows[:max_rows], va_rows[:max(1, max_rows // 4)]
    tok, base = load_model(model_name, tr_rows, seed)
    base_total = sum(p.numel() for p in base.parameters())
    if out and model_name == OFFLINE:  # the base is random + briefly pre-trained: keep it to reload
        base.save_pretrained(Path(out) / "base")
        tok.save_pretrained(Path(out) / "base")
    model = get_peft_model(base, lora.make_config(rank, alpha, targets=targets))
    trainable, total = lora.count_parameters(model)
    train_ex = [data.encode(tok, r, max_len) for r in tr_rows]
    val_ex = [data.encode(tok, r, max_len) for r in va_rows]
    pad = tok.pad_token_id
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)
    steps_total = epochs * math.ceil(len(train_ex) / batch_size)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / 10) * max(0.05, 1 - s / steps_total))
    rng = random.Random(seed)
    curve = [{"epoch": 0, "train_loss": None, "val_loss": evaluate(model, val_ex, pad)}]
    step, tokens = 0, 0
    t_train = time.perf_counter()
    for ep in range(1, epochs + 1):
        model.train()
        running, n_run = 0.0, 0
        for b in _batches(train_ex, batch_size, rng, pad):
            loss = model(**b).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad()
            running, n_run, step = running + loss.item(), n_run + 1, step + 1
            tokens += int(b["attention_mask"].sum())
        curve.append({"epoch": ep, "train_loss": running / n_run,
                      "val_loss": evaluate(model, val_ex, pad)})
    train_seconds = time.perf_counter() - t_train
    best = min(curve[1:], key=lambda c: c["val_loss"])
    report = {
        "model": model_name, "base_parameters": base_total, "lora_rank": rank,
        "lora_alpha": alpha if alpha is not None else 2 * rank,
        "trainable_parameters": trainable, "trainable_percent": round(100 * trainable / total, 2),
        "train_rows": len(train_ex), "validation_rows": len(val_ex), "epochs": epochs,
        "steps": step, "val_loss_start": round(curve[0]["val_loss"], 4),
        "train_loss_last": round(curve[-1]["train_loss"], 4),
        "val_loss_last": round(curve[-1]["val_loss"], 4),
        "best_epoch": best["epoch"], "val_loss_best": round(best["val_loss"], 4),
        "train_val_gap": round(curve[-1]["val_loss"] - curve[-1]["train_loss"], 4),
        "val_rose_after_best": curve[-1]["val_loss"] > best["val_loss"] + 0.001,
        "tokens_per_second": round(tokens / train_seconds),
        "seconds_per_epoch": round(train_seconds / epochs, 1),
        "total_seconds": round(time.perf_counter() - t0, 1), "curve": curve,
    }
    if out:
        d = Path(out)
        d.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(d / "adapter")
        tok.save_pretrained(d / "adapter")
        (d / "loss.csv").write_text("epoch,train_loss,val_loss\n" + "".join(
            f"{c['epoch']},{'' if c['train_loss'] is None else round(c['train_loss'], 4)},"
            f"{round(c['val_loss'], 4)}\n" for c in curve))
        jsonl.write_jsonl(d / "train.jsonl", tr_rows)
    return report


def ascii_curve(curve: list[dict], width: int = 40) -> str:
    """Two-line loss chart for the terminal."""
    vals = [c["val_loss"] for c in curve] + [c["train_loss"] for c in curve if c["train_loss"]]
    hi = max(vals)
    lines = ["epoch  train    val"]
    for c in curve:
        t = "   -  " if c["train_loss"] is None else f"{c['train_loss']:.4f}"
        bar = "#" * max(1, round(width * c["val_loss"] / hi))
        lines.append(f"{c['epoch']:>5}  {t}  {c['val_loss']:.4f}  {bar}")
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--model", default=OFFLINE)
    p.add_argument("--out", default="runs/l04-cpu")
    p.add_argument("--rows", type=int, default=2000)
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=3e-3)
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--alpha", type=int)
    p.add_argument("--max-rows", type=int)
    p.add_argument("--max-len", type=int, default=160)
    p.add_argument("--threads", type=int)
    p.add_argument("--data-dir", help="folder with train/validation/test.jsonl (e.g. Java output)")
    a = p.parse_args()
    rep = train(a.model, a.out, a.rows, a.epochs, a.batch_size, a.lr, a.rank, a.alpha, a.max_rows,
                a.max_len, threads=a.threads, data_dir=a.data_dir)
    print(ascii_curve(rep["curve"]))
    print(json.dumps({k: v for k, v in rep.items() if k != "curve"}, indent=2))


if __name__ == "__main__":
    main()
