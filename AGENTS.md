# AGENTS.md — AirBit Project Guide

This document provides architecture context, invariants, and development instructions for AI coding agents and contributors working on **AirBit**.

---

## Project Overview

**AirBit** is a CLI-first Python library for **low-VRAM sub-1-bit LLM compression and distillation**. It combines:

1. **AirLLM-style zero-duplication layer streaming** (`safetensors` index-based per-layer loading + PyTorch `meta`/eviction lifecycle) so 7B–70B FP16 teacher checkpoints can be processed one transformer block at a time on consumer/Colab GPUs (~1.5–4 GB peak VRAM).
2. **LittleBit / LittleBit-2 sub-1-bit latent factorization** (`LittleBitLinear`, truncated/randomized SVD → **Joint-ITQ** orthogonal rotation → **Dual-SVID** 3-way row/col/latent scale refinement → `SmoothSign` STE).
3. **Two-tier low-memory distillation**:
   - **Stage 3a:** Streaming 1-block-at-a-time local MSE + cosine activation distillation (never holds teacher and student blocks in accelerator memory simultaneously).
   - **Stage 3b + 4:** Shard-batched single-pass offline **top-$K$ teacher logit caching** (zstd) + end-to-end QAT with **Chunked Top-$K$ KL + CE Loss** (zero teacher VRAM, $O(\text{chunk\_size} \times V)$ peak logit memory).
4. **Compact bit-packing (`Stage 5`):** Packs binary latent factors $\tilde{U}, \tilde{V} \in \{-1, +1\}$ into `uint8` bitstreams (8 weights/byte) alongside FP16 multi-scale vectors and 4/8-bit embeddings/LM head, loadable directly as standard Hugging Face `AutoModelForCausalLM` models.

**Primary target model family:** **Gemma / Gemma 2 / Gemma 3** (`gemma`, `gemma2`, `gemma3`, `gemma3_text`), with a generic adapter fallback for Llama/Qwen/Mistral/Phi.

---

## Repository Structure

```text
airbit/
├── core/
│   ├── config.py           # CompressionConfig, DistillConfig, QATConfig, BPW <-> rank solver
│   ├── hardware.py         # CPU/SIMD/RAM/VRAM/disk detection & memory budget estimator
│   ├── checkpoint.py       # Atomic JSON JobState for resumable multi-hour streaming jobs
│   └── registry.py         # GemmaAdapter (Gemma 1/2/3 text & multimodal) + generic fallback
├── io/
│   ├── streamer.py         # SafetensorsLayerStreamer (zero-duplication byte-slice reads + eviction)
│   ├── model_io.py         # stream_convert_model, pack_airbit_checkpoint, load_airbit_causal_lm
│   └── logit_cache.py      # Single-pass streaming top-K teacher logit extractor & zstd shards
├── quant/
│   ├── svd_itq.py          # Truncated/randomized SVD, Joint-ITQ Procrustes rotation, Dual-SVID ALS
│   ├── littlebit_linear.py # LittleBitLinear (two-step low-rank matmul, SmoothSignSTE, pack/unpack)
│   └── packer.py           # Vectorized uint8 bit-packing/unpacking & atomic safetensors I/O
├── train/
│   ├── blockwise.py        # Stage 3a: Streaming 1-block teacher vs student MSE + cosine trainer
│   ├── chunked_kl.py       # Fused chunked top-K KL + next-token CE loss
│   └── qat_trainer.py      # Stage 4: End-to-end offline QAT (grad-ckpt, optional 8-bit AdamW)
├── eval/
│   └── benchmark.py        # Perplexity, parameter footprint, RSS/VRAM peak, decode tok/s
└── cli.py                  # Typer CLI entrypoint (`airbit`)
notebooks/
└── colab_pro_gemma_airbit.ipynb  # Google Colab Pro GPU workflow for Gemma 2 / Gemma 3
tests/                      # Unit & end-to-end Gemma 2 / Gemma 3 pytest suite
```

---

## Key Mathematical & Engineering Invariants

When modifying the codebase, **always preserve these invariants**:

1. **Never materialize dense $\hat{W} = \hat{U}\hat{V}^T$ in `LittleBitLinear.forward`.**
   Always execute the two-step factorized matmul:
   `x -> (x * s_v_row) @ Bin(V) -> (* s_lat) @ Bin(U)^T -> (* s_u_row) + bias`.
2. **Exact QAT ↔ Packed numerical parity.**
   `LittleBitLinear.pack()` must remove `u_latent`/`v_latent` shadow parameters, store `uint8` `u_packed`/`v_packed` buffers, and produce outputs matching pre-pack QAT outputs within `atol=1e-5`.
3. **Never duplicate full safetensors checkpoints on disk.**
   `SafetensorsLayerStreamer` reads directly from `model.safetensors.index.json` / `model.safetensors` via `safetensors.safe_open`.
4. **Never compress embeddings or `lm_head` to sub-1-bit.**
   Sub-1-bit quantization applies only to transformer attention & MLP linear projections (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`).
5. **Respect Gemma-specific architecture details:**
   - Embedding scaling by $\sqrt{\text{hidden\_size}}$.
   - Gemma RMSNorm uses `(1 + weight)` offset.
   - Tied embeddings (`tie_word_embeddings=True`): deduplicate shared tensor storage pointers before calling `safetensors.torch.save_file`.
   - Gemma 3 dual RoPE (`Gemma3RotaryEmbedding` requires `layer_type` from `config.layer_types[layer_idx]` when `rotary_emb.rope_type` is a `dict`).
   - Multimodal Gemma 3 checkpoints nest text weights under `language_model.model.layers.*`.
6. **Crash-safe resumability:**
   All checkpoint writes (`JobState.save`, `save_layer_safetensors`, `save_logit_shard`) must remain atomic (`write temp -> os.replace`).

---

## Development, Testing & Linting Commands

```bash
# Setup (Python 3.11–3.13 via uv)
uv venv .venv --python 3.13
source .venv/bin/activate
uv pip install --torch-backend=cpu -e ".[dev]"   # CPU/laptop
# Or on CUDA / Colab Pro:
# uv pip install -e ".[dev,cuda]"

# Run full test suite (includes end-to-end Gemma 2 & Gemma 3 pipelines)
pytest -v

# Run linter
ruff check airbit tests

# Verify CLI
airbit --help
airbit inspect
```

---

## Roadmap & Next Engineering Milestones

- **Phase 4a — Custom GPU Kernel:** Fused Triton bit-unpack + low-rank GEMV kernel (`airbit/runtime/triton_kernel.py`) for CUDA GPUs.
- **Phase 4b — Native CPU SIMD Kernel:** C++20/pybind11 AVX2 / AVX-VNNI / AVX-512 / NEON packed binary GEMV kernel for fast laptop & edge inference without unpacking to FP16/BF16.
- **Phase 4c — CPU-Offloaded Optimizer QAT:** Layer-wise optimizer state offloading for 27B–70B end-to-end QAT on 12–16 GB GPUs.
- **Phase 5 — Local Web Studio UI:** FastAPI + lightweight local dashboard wrapping the CLI pipeline with live VRAM/loss charts and interactive chat comparison.
