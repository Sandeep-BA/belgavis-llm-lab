"""An offline stand-in for the 0.5B model: a ~1M-parameter Qwen2-architecture network with a
byte-level BPE tokenizer trained on the lesson data. No download. Author: Sandeep Belgavi.

It is NOT a pre-trained language model: its weights start random. That is fine for the lesson,
which is about how LoRA behaves (parameter counts, loss curves, overfitting). It is why this path
runs anywhere in minutes, and why its answers are not a statement about real LLMs.
"""

from __future__ import annotations

from belgavi_llm.l04_lora.data import EOT, IM_END, IM_START, render_prompt, split_row

CHAT_TEMPLATE = (
    "{% for m in messages %}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n"
    "{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"
)


def build_tokenizer(rows: list[dict], vocab_size: int = 1000):
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    from transformers import PreTrainedTokenizerFast

    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size, special_tokens=[EOT, IM_START, IM_END],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    texts = [p + c for p, c in (split_row(r) for r in rows)]
    tok.train_from_iterator(texts, trainer)
    fast = PreTrainedTokenizerFast(tokenizer_object=tok, pad_token=EOT, eos_token=IM_END)
    fast.chat_template = CHAT_TEMPLATE
    return fast


def build_model(vocab_size: int, seed: int = 0):
    import torch
    from transformers import Qwen2Config, Qwen2ForCausalLM

    torch.manual_seed(seed)
    cfg = Qwen2Config(
        vocab_size=vocab_size, hidden_size=128, intermediate_size=256, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=512,
        tie_word_embeddings=True, bos_token_id=None,
    )
    return Qwen2ForCausalLM(cfg)


def pretrain(model, tok, steps: int = 400, batch_size: int = 32, lr: float = 3e-3, seed: int = 0,
             max_len: int = 96) -> float:
    """Stand-in for 'pre-training': learn the case language and the reply sentences, but never
    which reply belongs to which case. Uses a different synthetic corpus (seed 99) than the
    lesson's splits. Returns the final loss. That pairing is exactly what fine-tuning adds."""
    import random

    import torch

    from belgavi_llm.l03_data import synth

    rows = synth.generate(1500, seed=99, dirty=False)
    texts = []
    for r in rows:
        sys_, user, reply = (m["content"] for m in r["messages"])
        texts.append(f"{IM_START}user\n{user}{IM_END}\n")
        texts.append(f"{IM_START}assistant\n{reply}{IM_END}\n")
    ids = [tok(t, add_special_tokens=False)["input_ids"][:max_len] for t in texts]
    rng = random.Random(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    model.train()
    loss = torch.tensor(0.0)
    for step in range(steps):
        batch = rng.sample(ids, batch_size)
        n = max(map(len, batch))
        x = torch.tensor([b + [tok.pad_token_id] * (n - len(b)) for b in batch])
        mask = torch.tensor([[1] * len(b) + [0] * (n - len(b)) for b in batch])
        y = x.masked_fill(mask == 0, -100)
        for g in opt.param_groups:
            g["lr"] = lr * min(1.0, (step + 1) / 20) * max(0.05, 1 - step / steps)
        loss = model(input_ids=x, attention_mask=mask, labels=y).loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        opt.zero_grad()
    return loss.item()


__all__ = ["CHAT_TEMPLATE", "build_model", "build_tokenizer", "pretrain", "render_prompt"]
