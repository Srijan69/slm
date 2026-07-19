# SLM — A Small Language Model from Scratch

A decoder-only Transformer built **from scratch**, targeting **~300M parameters**, trained **100% locally**. Same architecture family as LLaMA / Mistral / Claude. The goal is not to match a frontier model's *capability* (impossible at this scale) but to reproduce its *methodology* — the full pretrain → SFT → preference-optimization → Constitutional-AI recipe — at tiny scale.

> **Status:** Phase 3.5 (Kaggle GPU pretraining) in progress — 51 tests green. 300M verified locally: 298.6M params, one fwd+bwd+AdamW step peaks at **5.66 GB RAM** (fits in 15.7 GB), ~50 tok/s on CPU. Single-batch overfit sanity passes. wikitext-tiny smoke run passes end-to-end (100 steps, loss 7.6 → 6.44). TensorBoard logging wired into the trainer. **Kernel v1 pushed to Kaggle and running** (`kommidisaisrijan/slm-pretrain`).

---

## Project Goals

| Goal | Decision | Notes |
|------|----------|-------|
| Model size | **~300M params** | `configs/medium.yaml` ✓. `base.yaml` stays as the ~7M "nano" dev config. |
| Training location | **Kaggle free GPUs** (local = dev only) | CPU laptop does dev/validation; real pretraining on Kaggle (30h/week, T4×2/P100, 12h sessions) via the `kaggle` CLI. ~50 tok/s on CPU makes local pretraining a months-long non-starter. |
| Tokenizer | **Byte-level BPE** ✓ | GPT/tiktoken-style: no `<unk>`, handles code/unicode/emoji. Replaced the hand-rolled word-level BPE. |
| End goal | **Claude-Sonnet-*like methodology*** | Base → SFT (chat) → DPO → Constitutional AI. Similar in *kind*, not in scale. |

### Hardware reality (why some choices are what they are)
- **CPU:** Intel Core 7 150U (12 threads) · **RAM:** 15.7 GB · **GPU:** none (integrated only) · **torch:** CPU build.
- 300M pretraining to convergence on CPU is a **weeks-to-months** effort — so pretraining runs on **Kaggle free GPUs** and the laptop handles development, tests, and verification. Design is still memory- and compute-frugal: gradient checkpointing, small batch + large gradient accumulation, uint16 memmap token streams.

---

## Architecture

Decoder-only Transformer. One forward pass:

```
token IDs (B, T)
  │
  ▼  Embedding  (vocab × d_model, weight-tied to LM head)
  │
  ▼  ┌───────────── TransformerBlock × N ─────────────┐
     │  x → RMSNorm → GroupedQueryAttention → + (residual)
     │  x → RMSNorm → SwiGLU FFN            → + (residual)
     └────────────────────────────────────────────────┘
  │
  ▼  RMSNorm (final)
  │
  ▼  LM Head  (Linear d_model → vocab)
  │
  ▼  logits (B, T, vocab)   → next-token distribution at every position
```

| Component | Choice | Why | File |
|-----------|--------|-----|------|
| Positional encoding | **RoPE** | Rotates Q/K by position; relative distance falls out of Q·K. No learned table → better length generalization. | `model/rope.py` |
| Normalization | **RMSNorm** (pre-norm) | ~10% faster than LayerNorm, equal quality. Pre-norm = stabler training. | `model/feedforward.py` |
| Attention | **Grouped Query Attention** | 8 query heads share 2 KV heads → 4× smaller KV-cache at inference. | `model/attention.py` |
| Activation | **SwiGLU** | Gated FFN, beats ReLU/GELU. Hidden ≈ 2.667× (3 matrices) to match param budget. | `model/feedforward.py` |
| Inference | **KV-Cache** | O(1) per generated token instead of O(n²). | `model/attention.py`, `inference/generate.py` |
| Output | **Weight tying** | Embedding and LM head share weights — saves vocab×d_model params. | `model/transformer.py` |

### Config comparison

| | nano (`base.yaml`) | **medium (`medium.yaml`, target)** |
|--|--|--|
| Params | ~7M | **~300M** |
| d_model | 256 | 1024 |
| n_layers | 6 | 24 |
| n_heads / n_kv_heads | 8 / 2 | 16 / 4 |
| vocab_size | 8000 | 32000 |
| context_length | 512 | 1024 |

---

## The path to "Claude-like" (methodology, not scale)

Architecture is **not** the gap between a base SLM and Claude — the post-training pipeline is. The plan is to run the same 4 stages, small:

1. **Pretraining** — next-token prediction on a text corpus → a base model that completes text.
2. **SFT (Supervised Fine-Tuning)** — train on instruction/response pairs with a `Human:`/`Assistant:` chat template → follows instructions instead of autocompleting.
3. **Preference optimization** — **DPO** (Direct Preference Optimization; simpler & local-friendly vs. full RLHF) on chosen/rejected pairs → aligns to preferred answers.
4. **Constitutional AI (RLAIF)** — Anthropic's signature step: the model critiques and revises its own outputs against a written "constitution" of principles → the thing that makes it Claude-*like* rather than just chatbot-like.

---

## Project Structure

```
slm/
├── configs/
│   ├── base.yaml              # ~7M nano config (local dev / debugging)      ✓
│   └── medium.yaml            # ~300M target config                          ✓
├── data/
│   ├── download.py            # Fetch free datasets (HuggingFace)            ✓
│   └── preprocess.py          # Tokenize corpus → uint16 .bin (memmap)       ✓
├── tokenizer/
│   └── bpe.py                 # Byte-level BPE (256 byte base, no <unk>)      ✓
├── model/
│   ├── config.py              # Model/Training/Data/SLM config dataclasses   ✓
│   ├── rope.py                # Rotary Position Embedding                     ✓
│   ├── attention.py           # Grouped Query Attention + KV-Cache           ✓
│   ├── feedforward.py         # SwiGLU + RMSNorm                             ✓
│   └── transformer.py         # Full model + gradient checkpointing          ✓
├── training/
│   ├── dataset.py             # Sliding-window datasets (list + .bin memmap)  ✓
│   └── trainer.py             # AdamW + cosine LR + grad-accum + ckpt         ✓
├── inference/
│   └── generate.py            # Greedy / top-k / top-p / temperature          ✓
├── kaggle/
│   ├── kernel-metadata.json   # Kernel spec (GPU + internet, private)         ✓
│   └── slm_pretrain.py        # Kernel entry: clone → deps → restore → train  ✓
├── scripts/
│   └── verify_300m.py         # 300M fwd/bwd RAM + tok/s verification         ✓
├── tests/                     # 51 tests: tokenizer, model, trainer,
│                              #   preprocess, pipeline, overfit, kaggle, TB   ✓
├── train.py                   # End-to-end entry script (idempotent stages)   ✓
└── requirements.txt                                                            ✓
```

Legend: ✓ done · ⟳ in progress · ☐ todo

---

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate           # Windows (PowerShell)
pip install -r requirements.txt

# Sanity-check the architecture (all should print OK)
python -m model.rope
python -m model.attention
python -m model.feedforward
python -m model.transformer      # prints param count + shape test
```

---

## Roadmap / TODO

### Phase 0 — Foundation ✓ (done)
- [x] Project structure + YAML config system
- [x] RoPE, GQA + KV-Cache, SwiGLU + RMSNorm, full Transformer forward pass
- [x] Dataset, Trainer (AdamW + cosine LR + grad-accum), generation with sampling

### Phase 1 — Tokenizer (byte-level BPE) ✓ (done)
- [x] Rewrite `tests/test_tokenizer.py` for byte-level: round-trip holds for **arbitrary** unicode + code, not just seen words (21 tests)
- [x] Rewrite `tokenizer/bpe.py` as GPT/tiktoken-style byte-level BPE:
  - [x] 256 base byte tokens (every byte is representable → no `<unk>`)
  - [x] Merge training over byte-pair stats up to `vocab_size`
  - [x] `encode` / `decode` operating on UTF-8 bytes (byte-exact round-trip)
  - [x] Regex pre-tokenization split (GPT-2 pattern) so merges don't cross word/punct boundaries
  - [x] `save` / `load` (JSON: vocab + merges)
- [x] Watched every test fail before implementing (TDD), then green

### Phase 2 — 300M config + memory fitting ✓ (done)
- [x] Create `configs/medium.yaml` (~300M: d_model 1024, 24 layers, 16/4 heads, vocab 32000, ctx 1024)
- [x] Add **gradient checkpointing** to `TransformerBlock`/`SLM` (wire `use_gradient_checkpointing` through config + trainer) to fit in 15.7 GB
- [x] Verify a single 300M forward/backward pass runs locally: **298.6M params, peak 5.66 GB RAM, ~50 tok/s** (`python -m scripts.verify_300m`)
- [x] Sanity: overfit one tiny batch to ~0 loss (pinned as `tests/test_overfit.py`)

### Phase 3 — Data + end-to-end training ✓ (done)
- [x] Write `train.py`: config → download → train tokenizer → tokenize (`data/preprocess.py`) → dataloaders → `Trainer.train()` — every stage idempotent/resumable
- [x] Write `data/preprocess.py` (tokenize corpus → raw uint16 `.bin`, memmap-loaded by `BinTokenDataset`)
- [x] Offline end-to-end pipeline test (micro model, `tests/test_train_pipeline.py`: artifacts created, reused, resumable)
- [x] Smoke-test on `wikitext-tiny` (~10MB), ~100 steps, confirm loss decreases — passed (loss 7.6 → 6.44 in 100 CPU steps, `configs/smoke.yaml`)
- [x] Add TensorBoard (local) logging of loss / LR / grad-norm / tokens-per-sec (`SummaryWriter` → `cfg.log_dir`, one point per optimizer step + `val/loss` per eval; pinned by `tests/test_tensorboard_logging.py`)

### Phase 3.5 — Kaggle GPU pretraining ⟳ **← current**
- [x] Git init + `.gitignore` + first GitHub push → https://github.com/Srijan69/slm (Kaggle kernel clones the repo)
- [x] Kernel wrapper (`kaggle/`): `kernel-metadata.json` (GPU + internet, private) + `slm_pretrain.py` — clones the public repo, installs only the deps Kaggle lacks (never `pip install -r requirements.txt`: the torch pin would clobber Kaggle's CUDA build), restores a prior session's output (corpus/.bin/tokenizer/checkpoints) from `/kaggle/input`, auto-resumes from the highest-step checkpoint. Pinned by `tests/test_kaggle_kernel.py`.
- [x] Kaggle API token + CLI auth: new fine-grained `KGAT_…` tokens are **Bearer-only** — they 401 under the CLI's default basic auth (`kaggle.json`). Working path: set the `KAGGLE_API_TOKEN` env var (the bundled `kagglesdk` client sends it as a Bearer header before falling back to basic auth). Username `kommidisaisrijan` set in `kernel-metadata.json` `id`; pushed with `kaggle kernels push -p kaggle`
- [ ] First GPU run on `wikitext` — kernel v1 pushed + RUNNING ⟳ (https://www.kaggle.com/code/kommidisaisrijan/slm-pretrain); verify checkpoints save + resume across 12h session cap (attach previous kernel output as a data source)
- [ ] Real pretraining run to convergence (30h/week budget; pull checkpoints down for local inference)

### Phase 4 — Generation + evaluation ☐
- [ ] Verify KV-Cache output matches non-cached generation (correctness guard)
- [ ] Generate first text samples from a pretrained checkpoint
- [ ] Track validation perplexity over training

### Phase 5 — Post-training (the "Claude-like" part) ☐
- [ ] Define a chat template (`Human:` / `Assistant:` + special tokens)
- [ ] **SFT**: fine-tune on an instruction dataset (e.g. a small subset of an open SFT set)
- [ ] **DPO**: preference optimization on chosen/rejected pairs
- [ ] **Constitutional AI (RLAIF)**: self-critique + revision loop against a written constitution
- [ ] Package inference as a simple chat REPL

---

## Free Resources

| Resource | Where |
|----------|-------|
| Datasets | `python -m data.download --dataset wikitext-tiny` (HuggingFace `datasets`) |
| Local logging | TensorBoard (`tensorboard --logdir logs`) |
| Open SFT/preference data | HuggingFace Hub (for Phase 5) |

---

## Design Principles

- **From scratch**: every core component (tokenizer, RoPE, attention, training loop) is implemented by hand — no `transformers` model classes.
- **Config-driven**: never hardcode hyperparameters in model files; everything reads from `model/config.py` / YAML.
- **Test-first on the fragile parts**: the tokenizer is pinned by round-trip tests because a silent bug there corrupts all training.
- **Memory-frugal**: designed around a 15.7 GB CPU-only ceiling.
