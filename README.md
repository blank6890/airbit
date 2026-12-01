# AirBit

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)

**Low-VRAM streaming sub-1-bit LLM compression and distillation** — combining **AirLLM-style zero-copy layer streaming** with **LittleBit / LittleBit-2** sub-1-bit latent factorization (`Joint-ITQ` + `Dual-SVID`), **block-wise local distillation**, **offline top-K teacher logit caching**, and **chunked KL QAT**.

Built CLI-first with first-class **Gemma / Gemma 2 / Gemma 3** support, designed to convert and distill large open-weights models on consumer GPUs or **Google Colab Pro** and deploy compact bit-packed models on laptops & edge hardware.

---

## How It Works

```text
HF Teacher (FP16/BF16, 7B-70B)
  ├─► Stage 1-2 (`airbit convert`)      Stream 1 layer at a time → SVD → Joint-ITQ → Dual-SVID
  ├─► Stage 3a  (`airbit distill`)      Stream 1 teacher + 1 student block → local MSE + cosine loss
  ├─► Stage 3b  (`airbit cache-logits`) Single-pass streaming → zstd top-K teacher logits on SSD
  ├─► Stage 4   (`airbit qat`)          End-to-end low-memory QAT (SmoothSign + Chunked KL, 0 teacher VRAM)
  └─► Stage 5   (`airbit pack`)         Bit-pack U, V into uint8 (8 weights/byte) → HF CausalLM edge model
```

### Key Features
- **Zero-Duplication Layer Streaming:** Reads individual transformer layers directly from Hugging Face `safetensors` shards without copying the full checkpoint on disk.
- **LittleBit-2 Latent Geometry Alignment:** Truncated/randomized SVD + **Joint-ITQ** orthogonal rotation + 3-way closed-form **Dual-SVID** multi-scale refinement (zero inference overhead).
- **First-Class Gemma 2 & Gemma 3 Support:** Automatically handles `model.layers.*` and multimodal `language_model.model.layers.*` prefixes, $\sqrt{d}$ embedding scale, Gemma RMSNorm `(1+w)`, tied embeddings, logit soft-capping, and Gemma 3 dual sliding/full RoPE.
- **Crash-Safe Resumability:** Atomic per-layer and per-shard checkpointing (`airbit_job_state.json`) so long runs resume cleanly after interruptions.
- **Memory-Efficient Offline KD:** Decouples teacher memory completely via zstd-compressed top-$K$ logit shards and computes KL + CE loss in sequence chunks so VRAM never spikes on large vocabularies ($256\text{k}+$).

---

## Installation

### Local (CPU / Laptop)
```bash
git clone https://github.com/blank6890/airbit.git
cd airbit
uv venv --python 3.13
source .venv/bin/activate
uv pip install --torch-backend=cpu -e ".[dev]"
```

### CUDA / Google Colab Pro
```bash
pip install "airbit[cuda] @ git+https://github.com/blank6890/airbit.git"
```

---

## CLI Quickstart

```bash
# 1. Inspect local hardware & estimate Gemma memory/disk budgets (zero RAM model load)
airbit inspect google/gemma-2-2b-it --bpw 0.5

# 2. Stage 1-2: Stream-convert 1 layer at a time with LittleBit-2 Joint-ITQ
airbit convert google/gemma-2-2b-it --out ./runs/gemma2-2b-0.5bpw --bpw 0.5 --boost-edges 0.15

# 3. Stage 3a: Streaming block-wise local activation distillation
airbit distill google/gemma-2-2b-it \
    --student ./runs/gemma2-2b-0.5bpw \
    --out ./runs/gemma2-2b-distilled \
    --num-samples 128 --seq-len 512 --epochs 3

# 4. Stage 3b + 4: Offline top-64 teacher logit cache + end-to-end chunked-KL QAT
airbit cache-logits google/gemma-2-2b-it --out ./runs/gemma2-logits --top-k 64
airbit qat \
    --student ./runs/gemma2-2b-distilled \
    --cache ./runs/gemma2-logits \
    --out ./runs/gemma2-2b-qat \
    --max-steps 200 --use-8bit-adam

# 5. Stage 5: Bit-pack into compact uint8 .airbit safetensors, benchmark & chat
airbit pack ./runs/gemma2-2b-qat --out ./runs/gemma2-2b-packed
airbit bench ./runs/gemma2-2b-packed
airbit chat ./runs/gemma2-2b-packed
```

---

## Google Colab Pro Notebook

Open [notebooks/colab_pro_gemma_airbit.ipynb](notebooks/colab_pro_gemma_airbit.ipynb) in Google Colab Pro (T4 / L4 / A100) to compress & distill `google/gemma-2-2b-it`, `google/gemma-3-4b-it`, or `google/gemma-3-27b-it` and export the packed checkpoint to Google Drive for local inference.

---

## Development & Contributing

See [AGENTS.md](AGENTS.md) for architecture invariants, module boundaries, and roadmap details.

```bash
pytest -v
ruff check airbit tests
```

## License

Licensed under the [Apache License 2.0](LICENSE).

## Acknowledgements

Inspired by [lyogavin/airllm](https://github.com/lyogavin/airllm) and [SamsungLabs/LittleBit](https://github.com/SamsungLabs/LittleBit) (LittleBit, NeurIPS 2025 & LittleBit-2, ICML 2026).
