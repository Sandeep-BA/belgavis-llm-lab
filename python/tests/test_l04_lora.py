"""Author: Sandeep Belgavi. Offline, CPU. Torch-dependent tests skip when torch is not installed."""

import importlib.util

import pytest

from belgavi_llm.l04_lora import data, lora, train_gpu

TINY_CFG = {"hidden_size": 128, "intermediate_size": 256, "num_hidden_layers": 2,
            "num_attention_heads": 4, "num_key_value_heads": 2}


def _rows(n=40):
    from belgavi_llm.l03_data import synth

    return synth.generate(n, dirty=False)


def test_render_and_split_row():
    row = _rows(1)[0]
    prompt, completion = data.split_row(row)
    assert prompt.startswith("<|im_start|>system\n")
    assert prompt.endswith("<|im_start|>assistant\n")
    assert completion == row["messages"][-1]["content"] + "<|im_end|>\n"


def test_lora_param_formula_matches_hand_count():
    # q_proj of the tiny model: 128x128, r=8 -> 8 * (128 + 128) = 2048 per layer
    assert lora.lora_params(TINY_CFG, 8, ["q_proj"]) == 2048 * 2
    # k_proj/v_proj map 128 -> 64 (2 kv heads of 32)
    assert lora.lora_params(TINY_CFG, 8, ["k_proj"]) == 8 * (128 + 64) * 2


def test_params_scale_linearly_with_rank():
    assert lora.lora_params(TINY_CFG, 32) == 2 * lora.lora_params(TINY_CFG, 16)


def test_4bit_is_a_quarter_of_16bit():
    n = lora.QWEN25_15B["hidden_size"] * 1e9
    assert lora.weight_gib(n, 4) == pytest.approx(lora.weight_gib(n, 16) / 4)


def test_qlora_needs_least_memory_and_adapters_are_a_small_share():
    (_, full), (_, plain), (_, q) = lora.memory_table()
    assert full > plain > q
    assert lora.lora_params(lora.QWEN25_15B, 16) < 0.02 * lora.QWEN25_15B_TOTAL_PARAMS


def test_eval_prompts_are_fixed_and_spread():
    rows = _rows(100)
    a, b = data.eval_prompts(rows), data.eval_prompts(list(reversed(rows)))
    assert a == b and len(a) == 20
    assert len({r["id"] for r in a}) == 20


def test_to_prompt_completion():
    pc = data.to_prompt_completion(_rows(1))[0]
    assert pc["prompt"][-1]["role"] == "user" and pc["completion"][0]["role"] == "assistant"


def test_gpu_path_skips_cleanly_without_cuda(capsys, monkeypatch):
    monkeypatch.setattr(train_gpu, "has_cuda", lambda: False)
    monkeypatch.setattr("sys.argv", ["train_gpu"])
    assert train_gpu.main() == 0
    assert "skipping" in capsys.readouterr().out


_HAVE = all(importlib.util.find_spec(m) for m in ("torch", "peft", "transformers", "tokenizers"))
needs_torch = pytest.mark.skipif(not _HAVE, reason="install python[cpu] and peft for these tests")


@pytest.fixture()
def tiny_setup():
    from belgavi_llm.l04_lora import tiny

    rows = _rows(200)
    tok = tiny.build_tokenizer(rows)
    return rows, tok, tiny.build_model(len(tok))


@needs_torch
def test_peft_trainable_count_matches_formula(tiny_setup):
    from peft import get_peft_model

    _, tok, base = tiny_setup
    cfg = {**TINY_CFG}
    for r in (4, 16):
        model = get_peft_model(base, lora.make_config(r))
        trainable, _ = lora.count_parameters(model)
        assert trainable == lora.lora_params(cfg, r)
        base = model.unload()


@needs_torch
def test_labels_mask_the_prompt(tiny_setup):
    rows, tok, _ = tiny_setup
    ex = data.encode(tok, rows[0], max_len=300)
    n_masked = sum(1 for x in ex["labels"] if x == data.IGNORE)
    prompt, _ = data.split_row(rows[0])
    assert n_masked == len(tok(prompt, add_special_tokens=False)["input_ids"])
    assert any(x != data.IGNORE for x in ex["labels"])


@needs_torch
def test_lora_starts_as_the_base_model(tiny_setup):
    """B is initialised to zero, so before training the adapted model equals the base."""
    import torch
    from peft import get_peft_model

    rows, tok, base = tiny_setup
    batch = data.collate([data.encode(tok, rows[0])], tok.pad_token_id)
    base.eval()
    before = base(**batch).logits
    model = get_peft_model(base, lora.make_config(8)).eval()
    assert torch.allclose(model(**batch).logits, before, atol=1e-5)


@needs_torch
def test_cpu_training_lowers_validation_loss(tmp_path):
    from belgavi_llm.l04_lora import train_cpu

    rep = train_cpu.train(out=str(tmp_path), rows=400, epochs=2, max_rows=120, seed=1)
    assert rep["val_loss_last"] < rep["val_loss_start"]
    assert (tmp_path / "adapter" / "adapter_config.json").exists()
    assert (tmp_path / "loss.csv").read_text().startswith("epoch,train_loss,val_loss")
    assert "epoch" in train_cpu.ascii_curve(rep["curve"])


@needs_torch
def test_trl_trainer_builds_and_steps_on_cpu(tiny_setup, tmp_path):
    """The same SFTTrainer wiring the GPU path uses, minus 4-bit, for 2 steps on CPU."""
    pytest.importorskip("trl")
    pytest.importorskip("datasets")
    rows, tok, base = tiny_setup
    trainer = train_gpu.build_trainer(base, tok, rows[:32], rows[32:48], tmp_path, batch_size=4,
                                      grad_accum=1, max_steps=2, use_cpu=True, lr=1e-3)
    trainer.train()
    assert trainer.state.global_step == 2


@pytest.mark.gpu
def test_gpu_qlora_smoke():
    if not train_gpu.has_cuda():
        pytest.skip("needs a CUDA GPU")
    pytest.skip("run `python -m belgavi_llm.l04_lora.train_gpu` instead: it downloads a model")
