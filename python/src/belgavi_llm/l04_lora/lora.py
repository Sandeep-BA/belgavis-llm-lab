"""What LoRA changes, as numbers. Author: Sandeep Belgavi.

A frozen weight ``W`` (d_out x d_in) gets a trainable update ``(alpha / r) * B @ A`` where
``A`` is r x d_in and ``B`` is d_out x r. Trainable parameters per adapted matrix: r*(d_in+d_out).
"""

from __future__ import annotations

ALL_LINEAR = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def lora_params(cfg: dict, r: int, targets: list[str] | tuple[str, ...] = tuple(ALL_LINEAR)) -> int:
    """Trainable LoRA parameters for a Qwen2-style decoder.

    ``cfg`` needs hidden_size, intermediate_size, num_hidden_layers, num_attention_heads,
    num_key_value_heads (head size = hidden_size / num_attention_heads).
    """
    h, ff = cfg["hidden_size"], cfg["intermediate_size"]
    kv = cfg["num_key_value_heads"] * (h // cfg["num_attention_heads"])
    shapes = {"q_proj": (h, h), "k_proj": (h, kv), "v_proj": (h, kv), "o_proj": (h, h),
              "gate_proj": (h, ff), "up_proj": (h, ff), "down_proj": (ff, h)}
    per_layer = sum(r * (shapes[t][0] + shapes[t][1]) for t in targets)
    return per_layer * cfg["num_hidden_layers"]


def make_config(r: int = 16, alpha: int | None = None, dropout: float = 0.05,
                targets: list[str] | None = None):
    from peft import LoraConfig

    return LoraConfig(r=r, lora_alpha=alpha if alpha is not None else 2 * r, lora_dropout=dropout,
                      target_modules=targets or ALL_LINEAR, task_type="CAUSAL_LM")


def count_parameters(model) -> tuple[int, int]:
    """(trainable, total) parameters, as PEFT's ``print_trainable_parameters`` reports them."""
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return trainable, sum(p.numel() for p in model.parameters())


# Qwen/Qwen2.5-1.5B-Instruct dimensions as published on its model card (confirm on the card
# before relying on them; see docs/04-lora.md). Used for arithmetic only, never as a measurement.
QWEN25_15B = {"hidden_size": 1536, "intermediate_size": 8960, "num_hidden_layers": 28,
              "num_attention_heads": 12, "num_key_value_heads": 2, "vocab_size": 151936}


def weight_gib(n_params: float, bits: float) -> float:
    return n_params * bits / 8 / 2**30


QWEN25_15B_TOTAL_PARAMS = 1.54e9  # as quoted on the model card; confirm before showing on a slide


def memory_table(n_params: float = QWEN25_15B_TOTAL_PARAMS, cfg: dict = QWEN25_15B,
                 rank: int = 16) -> list[tuple[str, float]]:
    """Arithmetic (NOT a measurement) for the bytes each approach must hold in GPU memory.

    Full fine-tune in mixed precision: 16-bit weights (2 B) + 16-bit gradients (2 B) + fp32 Adam
    moments (8 B) + fp32 master weights (4 B) = 16 B per parameter. LoRA keeps the 16-bit base
    frozen and trains only the adapters (fp32 weights, gradients, 2 Adam moments = 16 B each).
    QLoRA stores the frozen base in 4 bits (about 4.5 bits with NF4 block constants).
    Activations and the CUDA context come on top and depend on batch size and sequence length:
    those are what the measured peak VRAM captures.
    """
    adapters = lora_params(cfg, rank)
    gib = 2**30
    return [
        ("full fine-tune, 16-bit + Adam", n_params * 16 / gib),
        ("LoRA, 16-bit frozen base", (n_params * 2 + adapters * 16) / gib),
        ("QLoRA, 4-bit frozen base", (n_params * 4.5 / 8 + adapters * 16) / gib),
    ]


def main() -> None:
    n = lora_params(QWEN25_15B, 16)
    print(f"Qwen2.5-1.5B-Instruct, LoRA r=16 on all linear layers: {n:,} trainable parameters "
          f"({100 * n / QWEN25_15B_TOTAL_PARAMS:.2f}% of {QWEN25_15B_TOTAL_PARAMS:,.0f})")
    print("Weights + optimizer state only (arithmetic, not measured; activations come on top):")
    for name, g in memory_table():
        print(f"  {name:<32} {g:6.1f} GiB")


if __name__ == "__main__":
    main()
