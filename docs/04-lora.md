# Lesson 4: Fine-tune on a laptop GPU: LoRA and QLoRA

By Sandeep Belgavi.

You will fine-tune a small chat model on the lesson-3 help-desk data of Belgavi's Book Store (a fictional online bookstore), watch the loss curves, and see exactly which weights LoRA changes and why QLoRA fits an 8 GB card. Everything is synthetic (cases `CASE-xxxx`). The **CPU path runs end to end in a few minutes with no download**; the GPU path is the same idea on a real 1.5B model.

| | Java (primary) | Python |
|---|---|---|
| Code | `java/src/main/java/dev/belgavi/llm/l04/` | `python/src/belgavi_llm/l04_lora/` |
| Tests | `java/src/test/java/dev/belgavi/llm/l04/Lesson04Test.java` | `python/tests/test_l04_lora.py` |
| Does | builds the training JSONL with lesson 3's pipeline, calls the base and the fine-tuned model over HTTP, compares their answers on 20 fixed prompts | LoRA / QLoRA training (PEFT, TRL), the offline tiny model, loss curves, sweeps, a small OpenAI-compatible server |

**Why Java does not train.** PEFT, TRL and bitsandbytes are Python libraries on top of PyTorch and CUDA; there is no maintained Java equivalent that gives you LoRA on a 4-bit model. So Java does the two jobs it is good at here: it prepares the data the trainer reads, and it is the *application* that calls the trained model and checks what changed.

## 1. What LoRA changes

A transformer layer is mostly big weight matrices `W`. Full fine-tuning updates every entry of every `W`. LoRA freezes `W` and learns a small correction next to it:

```text
y = W x  +  (alpha / r) * B (A x)         W: d_out x d_in  (frozen)
                                          A: r x d_in      (trained, random start)
                                          B: d_out x r     (trained, zero start)
```

Three knobs:

- **Rank `r`** is the width of the bottleneck between `A` and `B`. Trainable parameters per adapted matrix are `r * (d_in + d_out)`, so they grow linearly with `r`. A higher rank can express a bigger change and costs more memory and time.
- **Alpha** scales the correction by `alpha / r`. A common starting point is `alpha = 2 * r` (this lesson's default). Doubling alpha at a fixed rank acts like a larger learning rate for the adapter.
- **Target modules** choose *which* matrices get an adapter. Attention only (`q_proj`, `v_proj`) is cheapest; "all linear" adds `k_proj`, `o_proj` and the three MLP projections (`gate_proj`, `up_proj`, `down_proj`) and is usually stronger.

`B` starts at zero, so before the first step the adapted model **is** the base model (a test checks this). Training moves it away. When you are done the adapter is a few megabytes; you can keep it separate, or merge `(alpha / r) * B A` into `W`.

`lora.lora_params(cfg, r, targets)` computes the trainable-parameter count from the model's shape; a test checks it against what PEFT reports for the tiny model.

## 2. Why QLoRA fits on 8 GB

Training must hold more than the weights: gradients and optimizer state too. Per parameter, a full fine-tune in mixed precision needs about 16 bytes (16-bit weight 2 + gradient 2 + two fp32 Adam moments 8 + fp32 master copy 4). LoRA keeps the base frozen, so it needs no gradients or optimizer state for it, only for the small adapters. QLoRA also stores the frozen base in **4 bits** (NF4 with double quantization), while the adapters and the maths stay in 16 bit.

For `Qwen/Qwen2.5-1.5B-Instruct` (1.54 B parameters, 28 layers, hidden size 1536, as listed on its model card; see "Sources"), this is **arithmetic, not a measurement**:

```text
$ python -m belgavi_llm.l04_lora.lora
Qwen2.5-1.5B-Instruct, LoRA r=16 on all linear layers: 18,464,768 trainable parameters (1.20% of 1,540,000,000)
Weights + optimizer state only (arithmetic, not measured; activations come on top):
  full fine-tune, 16-bit + Adam      22.9 GiB
  LoRA, 16-bit frozen base            3.1 GiB
  QLoRA, 4-bit frozen base            1.1 GiB
```

Weights and optimizer state only. Activations, the CUDA context and fragmentation come on top and depend on batch size and sequence length; gradient checkpointing trades time for less activation memory. That is why the real peak VRAM is a measurement (section 6), not this table. The table shows the *ratio*: for a 1.5B model plain LoRA also fits in 8 GB; the 4-bit base matters when the model grows. A 7B base is about 13 GiB in 16-bit but about 3.7 GiB in 4-bit (generic `weight_gib` arithmetic, not a measurement).

## 3. The three tiers

Pick yours with [HARDWARE.md](HARDWARE.md). Every command runs from the repository root.

### GPU: NVIDIA, 8 GB (Windows through WSL2)

Windows users: install WSL2 with an Ubuntu distribution and the NVIDIA driver for Windows (it provides CUDA inside WSL2), then work *inside* the Ubuntu shell. bitsandbytes and vLLM-class tools target Linux.

```sh
make setup-gpu                      # venv with torch (CUDA), peft, trl, bitsandbytes
. .venv/bin/activate
python -m belgavi_llm.hardware      # confirm the GPU is seen
python -m belgavi_llm.l04_lora.train_gpu --out runs/l04-gpu --epochs 2
```

`train_gpu` loads `Qwen/Qwen2.5-1.5B-Instruct` in 4-bit NF4, trains LoRA r=16 on all linear layers with TRL's `SFTTrainer` (loss on the reply only, gradient checkpointing, paged 8-bit AdamW) and prints one JSON report. Without a CUDA GPU it prints a message and exits 0. Exact pins are in section 8.

### CPU only (a few minutes, no download)

```sh
make setup-cpu                      # venv with CPU-only torch, peft, transformers
. .venv/bin/activate
python -m belgavi_llm.l03_data.demo --out data/cache/l03      # raw.jsonl from lesson 3
python -m belgavi_llm.l04_lora.train_cpu --out runs/l04-cpu   # LoRA on the offline tiny model
```

The CPU path uses a ~0.4M-parameter Qwen2-architecture network with a byte-level BPE tokenizer trained on the lesson data, built in `tiny.py`. It needs no download. Its weights start random and it gets a 400-step "pre-training" on *unpaired* case text and reply sentences (a different synthetic corpus), so it knows the vocabulary but not which reply answers which case. That pairing is what fine-tuning adds. It is a stand-in that makes the training mechanics runnable anywhere; **its answers say nothing about real LLMs**.

To use the real tiny model instead, `python -m belgavi_llm.l04_lora.train_cpu --model Qwen/Qwen2.5-0.5B-Instruct --max-rows 200 --epochs 1 --lr 2e-4 --out runs/l04-qwen` downloads about 1 GB (Apache-2.0) and is much slower per step. It was **not run for this doc** (the build environment could not reach Hugging Face), so no timing is claimed for it.

### Free cloud GPU (Colab / Kaggle)

Open [`notebooks/04-lora.ipynb`](../notebooks/04-lora.ipynb), choose a GPU runtime (a T4 works for the 1.5B QLoRA run), and run the cells top to bottom. It installs the pinned versions, runs the CPU warm-up, then the QLoRA cell, then a base-versus-tuned comparison. The numbers it prints are yours to record next to the GPU name it shows.

## 4. The training loop and its signals

The CPU trainer (`train_cpu.py`) is a plain PyTorch loop around a PEFT model, so you can see each signal:

- **Loss on the reply tokens only.** Prompt tokens get label `-100`, which the loss skips (a test checks the mask). Otherwise the model is paid for copying the case.
- **Train loss** falls almost always. It only says the model is fitting *these* rows.
- **Validation loss** is the honest curve: rows from customers the model never saw (lesson 3's split by customer). When validation loss stops falling or turns up while train loss keeps falling, the model has started memorising. Keep the epoch with the lowest validation loss.
- **Gap** = validation minus train loss at the end. A growing gap is overfitting.

### Measured: the CPU path end to end

Hardware: Intel Core i9-13900HX laptop (24 cores, 16 GB RAM, Windows 11), CPU only, with other jobs running on the machine, so the seconds are slower than an idle laptop. Python 3.13.5, torch 2.11.0, transformers 5.20.2, peft 0.21.2, trl 1.16.0, JDK 21.0.12.1, 2026-10-27. First the data, built in Java with lesson 3's code, from the raw file lesson 3's demo wrote:

```text
$ python -m belgavi_llm.l03_data.demo --out data/cache/l03
$ mvn -q -f java/pom.xml compile exec:java -Dexec.mainClass=dev.belgavi.llm.l04.TrainingExport -Dexec.args="data/cache/l03/raw.jsonl data/cache/l04"
clean=2000 train=1384 validation=195 test=421
--- what the model is shown (loss is computed only on the reply) ---
<|im_start|>system
You are the help-desk assistant for Belgavi's Book Store. Answer briefly and politely.<|im_end|>
<|im_start|>user
Tanishka-1 laptop E766: the for parcel help receipt we code library paperback arrived today<|im_end|>
<|im_start|>assistant
[reply] We have asked the courier for a fresh tracking update on your books and will email the result.
```

(The Python demo's JSON, `raw_rows: 2160`, is lesson 3's output; `TrainingExport` then cleans, de-duplicates and splits it by customer, so train and test share no customer.)

Then training on Java's `train.jsonl` / `validation.jsonl`:

```text
$ python -m belgavi_llm.l04_lora.train_cpu --data-dir data/cache/l04 --out runs/l04-cpu
epoch  train    val
    0     -    3.3672  ########################################
    1  0.2779  0.0892  #
    2  0.0893  0.0911  #
    3  0.0881  0.0901  #
    4  0.0863  0.0894  #
    5  0.0840  0.0927  #
    6  0.0798  0.0946  #
    7  0.0733  0.0826  #
    8  0.0699  0.0755  #
    9  0.0634  0.0773  #
   10  0.0564  0.0772  #
   11  0.0516  0.0824  #
   12  0.0444  0.0722  #
   13  0.0385  0.0734  #
   14  0.0329  0.0794  #
   15  0.0298  0.0763  #
{
  "model": "offline-tiny",
  "base_parameters": 424064,
  "lora_rank": 16,
  "lora_alpha": 32,
  "trainable_parameters": 65536,
  "trainable_percent": 13.39,
  "train_rows": 1384,
  "validation_rows": 195,
  "epochs": 15,
  "steps": 1305,
  "val_loss_start": 3.3672,
  "train_loss_last": 0.0298,
  "val_loss_last": 0.0763,
  "best_epoch": 12,
  "val_loss_best": 0.0722,
  "train_val_gap": 0.0465,
  "val_rose_after_best": true,
  "tokens_per_second": 10256,
  "seconds_per_epoch": 9.7,
  "total_seconds": 162.4
}
(wall 186 s)
```

How to read it: validation loss starts at 3.37 (the base knows the reply words but not which goes with which case), drops to 0.089 after one epoch, then creeps to a best of 0.0722 at epoch 12. Train loss keeps falling to 0.030, so the gap is 0.047 and validation has risen after its best: the early sign of overfitting. The loss is low from the first epoch because each reply is a fixed sentence per category; only the first few tokens carry real uncertainty (which category is this?).

### Measured: rank, target modules, overfitting

`python -m belgavi_llm.l04_lora.sweep <ranks|targets|overfit>` trains from scratch for each row (same seed; the data is lesson 3's Python generator and split, 1,384 training rows, the same count as the Java-built files above but a different split of customers into validation and test) and scores exact-match accuracy of the greedy reply on every fourth test case (104 cases). Same hardware as above. With 104 cases, one case is about one point, and the differences between close rows are within noise; treat the trends, not the third digit.

Rank (all linear layers, 15 epochs):

```text
rank  targets  train_rows  epochs  trainable  best_ep  val_best  val_last  train_last  test_acc  seconds
   4  all-linear       1384      15      16384       15    0.0723    0.0723      0.0589     0.462    170.7
  16  all-linear       1384      15      65536       12    0.0686    0.0756      0.0371     0.423    181.8
  64  all-linear       1384      15     262144       14    0.0594    0.0601       0.041     0.510    183.8
```

Rank 64 trains the most parameters and has both the lowest validation loss and the best accuracy. Between the other two the order flips: rank 16 has a *lower* validation loss than rank 4 (0.0686 vs 0.0723) yet scores lower (0.423 vs 0.462): loss and the thing you care about are different numbers (the next episode, on evaluation, is about exactly this).

Target modules (rank 16, 15 epochs):

```text
rank  targets  train_rows  epochs  trainable  best_ep  val_best  val_last  train_last  test_acc  seconds
  16  q,v              1384      15      14336       15    0.0894    0.0894      0.0802     0.308     79.0
  16  all-linear       1384      15      65536       12    0.0686    0.0756      0.0371     0.423    157.1
```

Adapting only `q_proj` and `v_proj` trains 4.6 times fewer parameters and learns far less in 15 epochs on this task.

Overfitting (rank 16, 25 epochs, once with 60 training rows, once with all 1,384):

```text
rank  targets  train_rows  epochs  trainable  best_ep  val_best  val_last  train_last  test_acc  seconds
  16  all-linear         60      25      65536        7    0.1108     0.127      0.0733     0.125     26.5
  16  all-linear       1384      25      65536       20    0.0621    0.0679      0.0231     0.567    251.2
```

The 60-row run shows overfitting plainly: validation loss is best at epoch 7 (0.1108) and has risen to 0.127 by epoch 25 while train loss keeps falling, and it answers only 12.5% of the test sample. With all rows the best validation loss is at epoch 20 (0.0621); by epoch 25 it is 0.0679 while train loss is 0.0231. Here the extra epochs did help accuracy over the 15-epoch run above (0.567 vs 0.423), even though validation loss had already turned up: on 104 cases that gap is real but not precise, and it is one seed.

## 5. Java: build the data, call the model, compare

`TrainingExport` is lesson 3's `DatasetBuilder` plus a printout of the exact ChatML text the trainer will see. `Compare` then asks two models the same 20 fixed prompts (`EvalPrompts.select`: 20 test rows spread evenly over the rows sorted by id, identical to Python's `data.eval_prompts`) through `HttpChatClient`, which speaks the OpenAI-compatible `/v1/chat/completions` protocol. That is what llama.cpp's `llama-server`, Ollama and vLLM expose, so the same Java works against a GGUF export of your fine-tuned model. For the CPU path this lesson ships a small local server (`l04_lora.serve`, bound to 127.0.0.1) where `model: "base"` turns the adapter off and `model: "tuned"` turns it on.

```sh
python -m belgavi_llm.l04_lora.serve --run runs/l04-cpu --port 8000 &
mvn -q -f java/pom.xml compile exec:java -Dexec.mainClass=dev.belgavi.llm.l04.Compare \
  -Dexec.args="http://127.0.0.1:8000 base tuned data/cache/l04/test.jsonl data/cache/l04/train.jsonl"
```

Measured, same run as above:

```text
CASE-1006 billing   base: Geetha-book                              tuned: We have started the refund for your o...
CASE-1036 login     base: Jenya-book                               tuned: We have flagged the charge for review...
CASE-1100 billing   base: Jenya-book                               tuned: We have asked the courier for a fresh...
CASE-1131 billing   base: Jenya-book                               tuned: We have asked the courier for a fresh...
CASE-1167 shipping  base: Geetha-book                              tuned: We have asked the courier for a fresh...
CASE-1195 refund    base: Jenya-book                               tuned: We have started the refund for your o...
CASE-1550 billing   base: Jenya-book on                            tuned: We have flagged the charge for review...
CASE-1655 login     base: Geetha-book                              tuned: Please reset your password from the s...
CASE-1863 login     base: Geetha-book                              tuned: Please reset your password from the s...
CASE-1979 feature   base: Jenya-book                               tuned: We have started the refund for your o...
CASE-2047 feature   base: Jenya-book for the                       tuned: We have flagged the charge for review...
CASE-2086 login     base: Jenya-book                               tuned: Thanks for the report. We have logged...
CASE-2170 billing   base: Jenya-book                               tuned: We have flagged the charge for review...
CASE-2341 feature   base: Jenya-book                               tuned: We have flagged the charge for review...
CASE-2399 shipping  base: Geetha-book                              tuned: We have started the refund for your o...
CASE-2554 shipping  base: Jenya-book                               tuned: We have asked the courier for a fresh...
CASE-2647 billing   base: Jenya-book for                           tuned: We have flagged the charge for review...
CASE-2720 shipping  base: Geetha-book                              tuned: We have asked the courier for a fresh...
CASE-2857 bug       base: Jenya-book                               tuned: Thanks for the report. We have logged...
CASE-2956 feature   base: Jenya-book                               tuned: Thanks for the idea. We have added it...
exact match   base  0/20   tuned 11/20
right category base  0/20   tuned 11/20
```

The base model (random start, a 400-step language-model warm-up) writes a customer handle and stops (`Jenya-book`) and never matches. The tuned model always writes one of the six real replies; 11 of 20 are the right one (chance is about 1 in 6, which is 3 of 20). A sample of 20 is small: on a 104-case sample the same recipe scored 0.423 (section 4). This is a smoke comparison, not an evaluation; the next episode does it honestly.

**GGUF export (GPU tier, not run here).** To serve the real fine-tuned model from llama.cpp: merge the adapter (`model = model.merge_and_unload()`; `model.save_pretrained(...)`), convert with llama.cpp's `convert_hf_to_gguf.py`, then `llama-server -m model.gguf --port 8080` and point `Compare` at `http://127.0.0.1:8080`. Quantization and GGUF get their own episode later, so this lesson stops at the command.

## 6. GPU numbers, measured on the RTX 4060 Laptop GPU (8 GB)

Measured on 2026-10-27 with the Belgavi's Book Store data (1,384 training rows, rank 16, native Windows 11, torch 2.11.0+cu128, bitsandbytes 0.50.2). 643 MiB of the card was held by other programs before each run.

**Speed caveat.** During the QLoRA run the GPU averaged 36% busy at about 47 W (laptop on AC power, Windows "Balanced" plan), so the seconds below are what this laptop did that night, not the card's best.

| Quantity | Value | Command |
|---|---|---|
| Time per epoch, QLoRA 1.5B, r=16 | 309.6 s (3.6 s/step; plain LoRA 16-bit: 241.3 s, 2.8 s/step) | `python -m belgavi_llm.l04_lora.train_gpu --out runs/l04-gpu --epochs 2` (`seconds_per_epoch`) |
| Peak VRAM, QLoRA 1.5B, r=16 | 2.10 GiB torch peak; 3,041 MiB whole card in `nvidia-smi` | same command (`peak_vram_gib`); cross-check `nvidia-smi --query-gpu=memory.used --format=csv -l 1` in a second shell |
| Peak VRAM, plain LoRA 16-bit 1.5B | 3.41 GiB torch peak; 4,957 MiB whole card | `python -m belgavi_llm.l04_lora.train_gpu --no-4bit --out runs/l04-gpu16 --epochs 1` |
| Tokens per second, QLoRA | not measured: not yet instrumented | add `include_num_input_tokens_seen="all"` to `SFTConfig` in `train_gpu.build_trainer` and divide `trainer.state.num_input_tokens_seen` by the training seconds |
| Eval loss by epoch (validation split) | QLoRA 0.0639 after epoch 1, 0.0519 after epoch 2 (LoRA 16-bit, 1 epoch: 0.0683); training loss fell 3.23 -> 0.04 over 2 epochs (final trainer mean 0.218) | same command (`eval_loss_by_epoch`; `train_gpu` sets `prediction_loss_only=True` so the evaluation keeps only the loss) |

![QLoRA and LoRA training loss on the RTX 4060](img/l04-loss.png)

The two loss curves lie on top of each other: on this task the 4-bit base learns as fast as the 16-bit base, for 1.3 GiB less memory. Loss falls from 3.2 to about 0.1 within the first quarter epoch.

![QLoRA run, second by second: GPU memory, busy and power](img/l04-qlora-15b-trace.png)

Memory sits flat at about 3 GiB on the whole card for the whole 11-minute run. The GPU averaged 36% busy at 47 W (peak 92%), so the 3.6 s/step is set by something other than the GPU (the CPU-side data path, Windows, the power plan). An earlier run on the same card took 11.5 s/step at about 20% busy and 15 W. Treat the seconds as "what this laptop did that night", not as a QLoRA benchmark.

## 7. Tests

```sh
mvn -B -ntp -f java/pom.xml test -Dtest=Lesson04Test   # this lesson's 5, offline, no model
pytest -q python/tests/test_l04_lora.py                # needs python[l04]; torch tests skip without it
ruff check python
```

Measured on a CPU-only Windows laptop (Python 3.13.5, CPU torch 2.14.1, `pip install -e "python[dev,l01,l02,l04]"`): lesson 4 alone gives `13 passed, 1 skipped` (the skip is the GPU smoke test). The whole Python suite (lessons 1 to 4) gives `60 passed, 8 skipped`: lesson 1's `fetch` step and the GPU or download checks of lessons 1, 2 and 4. The whole Java suite gives `Tests run: 40, Failures: 0, Errors: 0, Skipped: 1`. Without a GPU or without torch, the GPU-only and torch-only tests skip cleanly. The Python tests cover: the ChatML renderer, the LoRA parameter formula against PEFT's real count, prompt masking, "adapter starts equal to the base", CPU training lowering validation loss, the TRL trainer wiring (2 steps on CPU on the tiny model, same code as the GPU path minus 4-bit), the fixed eval prompts, and the GPU path exiting 0 without CUDA. The Java tests run `Compare` against a local stub HTTP server.

## 8. Versions, licences, sources

Pinned and checked against PyPI on 2026-10-22: `torch==2.14.1`, `transformers==5.20.2`, `peft==0.21.2` (Apache-2.0), `trl==1.16.0` (Apache-2.0), `bitsandbytes==0.50.2` (MIT), `tokenizers==0.23.3`. The notebook installs exactly these. The 4-bit GPU path was measured on the RTX 4060 (section 6); the 0.5B real-model CPU variant (section 3) was not run, so the automated tests cover only what section 7 says.

- Model: `Qwen/Qwen2.5-1.5B-Instruct` (Apache-2.0; confirm on the model card before the first download). Layer sizes used in section 2 come from the model card's config; the totals are arithmetic.
- LoRA: Hu et al., "LoRA: Low-Rank Adaptation of Large Language Models" (arXiv 2106.09685). QLoRA: Dettmers et al., "QLoRA: Efficient Finetuning of Quantized LLMs" (arXiv 2305.14314): NF4, double quantization, paged optimizers. Cited from the papers' titles and ids; open them before quoting a number.
- Libraries: Hugging Face PEFT (`LoraConfig`, `get_peft_model`, `prepare_model_for_kbit_training`), TRL (`SFTConfig`, `SFTTrainer`, prompt-completion datasets with `completion_only_loss`), `BitsAndBytesConfig`.

## 9. Troubleshooting

- *`No CUDA GPU found: skipping`* : expected on a CPU machine. Use the CPU path or the notebook.
- *Out of memory on 8 GB*: lower `--rank`, lower the batch size / `max_len` in `build_trainer`, keep gradient checkpointing on.
- *Windows*: run everything inside WSL2 Ubuntu, not PowerShell.
- *`runs/` or `data/cache/` in `git status`*: both are git-ignored on purpose; adapters and datasets never go in the repo.
