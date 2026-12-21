"""Rank / target-module / data-size sweeps on the CPU tiny model. Author: Sandeep Belgavi.

    python -m belgavi_llm.l04_lora.sweep ranks
    python -m belgavi_llm.l04_lora.sweep targets
    python -m belgavi_llm.l04_lora.sweep overfit

Each row trains from scratch (pre-train stand-in + LoRA) with the same seed and data, then scores
exact-match accuracy of the greedy reply on every 4th test case. Same numbers every run on the
same machine; they are measurements of the tiny stand-in model, not of a real LLM.
"""

from __future__ import annotations

import argparse
import tempfile

from belgavi_llm.l04_lora import data, generate, train_cpu

EXPERIMENTS = {
    "ranks": [dict(rank=r) for r in (4, 16, 64)],
    "targets": [dict(rank=16, targets=["q_proj", "v_proj"]), dict(rank=16)],
    "overfit": [dict(rank=16, max_rows=60, epochs=25), dict(rank=16, epochs=25)],
}


def run_one(**kw) -> dict:
    with tempfile.TemporaryDirectory() as d:
        rep = train_cpu.train(out=d, **kw)
        tok, model = generate.load_pair(d)
        _, _, test = data.lesson3_splits()
        rep["test_accuracy"] = generate.accuracy(model, tok, test[::4], tuned=True)
    return rep


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("experiment", choices=sorted(EXPERIMENTS))
    a = p.parse_args()
    print("rank  targets  train_rows  epochs  trainable  best_ep  val_best  val_last  train_last"
          "  test_acc  seconds")
    for kw in EXPERIMENTS[a.experiment]:
        r = run_one(**kw)
        tg = "q,v" if kw.get("targets") else "all-linear"
        print(f"{r['lora_rank']:>4}  {tg:<10} {r['train_rows']:>10}  {r['epochs']:>6}  "
              f"{r['trainable_parameters']:>9}  {r['best_epoch']:>7}  {r['val_loss_best']:>8}  "
              f"{r['val_loss_last']:>8}  {r['train_loss_last']:>10}  {r['test_accuracy']:>8.3f}  "
              f"{r['total_seconds']:>7}", flush=True)


if __name__ == "__main__":
    main()
