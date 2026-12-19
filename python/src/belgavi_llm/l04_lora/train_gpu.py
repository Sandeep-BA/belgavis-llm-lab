"""QLoRA on an NVIDIA GPU with TRL + PEFT + bitsandbytes. Author: Sandeep Belgavi.

    python -m belgavi_llm.l04_lora.train_gpu --out runs/l04-gpu           # 4-bit, Qwen2.5-1.5B
    python -m belgavi_llm.l04_lora.train_gpu --no-4bit --model Qwen/Qwen2.5-0.5B-Instruct

Without a CUDA GPU this prints a message and exits 0 (nothing crashes). It reports time per
epoch, peak VRAM and the validation loss by epoch as JSON (tokens per second is not instrumented;
see docs/04-lora.md, section 6).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from belgavi_llm.l04_lora import data, lora

DEFAULT_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"


def has_cuda() -> bool:
    try:
        import torch

        return bool(torch.cuda.is_available())
    except ImportError:
        return False


def build_trainer(model, tok, train_rows, val_rows, out, *, epochs=2, batch_size=4, grad_accum=4,
                  lr=2e-4, rank=16, alpha=None, max_len=256, bf16=False, fp16=False, use_cpu=False,
                  gradient_checkpointing=False, max_steps=-1):
    """An SFTTrainer over prompt/completion rows: loss on the assistant reply only."""
    from datasets import Dataset
    from trl import SFTConfig, SFTTrainer

    cfg = SFTConfig(
        output_dir=str(out), num_train_epochs=epochs, max_steps=max_steps,
        per_device_train_batch_size=batch_size, per_device_eval_batch_size=batch_size,
        gradient_accumulation_steps=grad_accum, learning_rate=lr, lr_scheduler_type="cosine",
        warmup_steps=5, logging_steps=5, eval_strategy="epoch", save_strategy="no",
        max_length=max_len, completion_only_loss=True, bf16=bf16, fp16=fp16, use_cpu=use_cpu,
        gradient_checkpointing=gradient_checkpointing, report_to="none", seed=0,
        prediction_loss_only=True,  # eval keeps only the loss, not full-vocabulary logits
        optim="paged_adamw_8bit" if (bf16 or fp16) and not use_cpu else "adamw_torch",
    )
    return SFTTrainer(
        model=model, args=cfg, processing_class=tok,
        train_dataset=Dataset.from_list(data.to_prompt_completion(train_rows)),
        eval_dataset=Dataset.from_list(data.to_prompt_completion(val_rows)),
        peft_config=lora.make_config(rank, alpha),
    )


def run(model_name: str = DEFAULT_MODEL, out: str = "runs/l04-gpu", four_bit: bool = True,
        epochs: int = 2, rows: int = 2000, data_dir: str | None = None, rank: int = 16) -> dict:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    train_rows, val_rows, _ = data.load_splits(data_dir) if data_dir else data.lesson3_splits(rows)
    tok = AutoTokenizer.from_pretrained(model_name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    bf16 = torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if bf16 else torch.float16
    kwargs = {"dtype": dtype, "device_map": {"": 0}}
    if four_bit:  # QLoRA: base weights stored as 4-bit NF4, maths in bf16/fp16
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=dtype)
    model = AutoModelForCausalLM.from_pretrained(model_name, **kwargs)
    if four_bit:
        from peft import prepare_model_for_kbit_training

        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    torch.cuda.reset_peak_memory_stats()
    trainer = build_trainer(model, tok, train_rows, val_rows, out, epochs=epochs, rank=rank,
                            bf16=bf16, fp16=not bf16, gradient_checkpointing=True)
    t0 = time.perf_counter()
    trainer.train()
    seconds = time.perf_counter() - t0
    trainable, total = lora.count_parameters(trainer.model)
    logs = trainer.state.log_history
    report = {
        "model": model_name, "four_bit": four_bit, "gpu": torch.cuda.get_device_name(0),
        "rank": rank, "trainable_parameters": trainable, "total_parameters": total,
        "train_rows": len(train_rows), "epochs": epochs,
        "seconds_per_epoch": round(seconds / epochs, 1),
        "peak_vram_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2),
        "eval_loss_by_epoch": [round(x["eval_loss"], 4) for x in logs if "eval_loss" in x],
        "train_loss_log": [round(x["loss"], 4) for x in logs if "loss" in x],
    }
    trainer.save_model(str(Path(out) / "adapter"))
    return report


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--out", default="runs/l04-gpu")
    p.add_argument("--no-4bit", action="store_true", help="plain LoRA in 16-bit (needs more VRAM)")
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--data-dir")
    a = p.parse_args()
    if not has_cuda():
        print("No CUDA GPU found: skipping the GPU path. Use train_cpu (CPU) or the notebook.")
        return 0
    print(json.dumps(run(a.model, a.out, not a.no_4bit, a.epochs, data_dir=a.data_dir,
                         rank=a.rank), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
