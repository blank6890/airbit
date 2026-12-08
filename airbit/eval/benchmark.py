"""Evaluation utilities: perplexity, memory footprint, and token/sec benchmarks."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

import psutil
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class BenchmarkResult:
    perplexity: float
    avg_nll: float
    tokens_evaluated: int
    decode_tok_per_sec: float
    ram_rss_mb: float
    cuda_peak_mb: float
    model_param_mb: float


def measure_model_footprint_mb(model: nn.Module) -> float:
    total_bytes = 0
    for p in model.parameters():
        total_bytes += p.numel() * p.element_size()
    for b in model.buffers():
        if b is not None:
            total_bytes += b.numel() * b.element_size()
    return total_bytes / (1024**2)


@torch.no_grad()
def evaluate_causal_lm(
    model: nn.Module,
    token_sequences: torch.Tensor,
    device: torch.device,
    gen_tokens: int = 32,
) -> BenchmarkResult:
    """Measure perplexity on `token_sequences` and autoregressive decode throughput."""
    model.eval()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    total_nll = 0.0
    total_tokens = 0

    for i in range(token_sequences.shape[0]):
        seq = token_sequences[i : i + 1].to(device=device, dtype=torch.long)
        if seq.shape[1] < 2:
            continue
        out = model(input_ids=seq, use_cache=False)
        logits = out.logits[:, :-1, :].float()
        targets = seq[:, 1:]
        nll = F.cross_entropy(
            logits.reshape(-1, logits.shape[-1]),
            targets.reshape(-1),
            reduction="sum",
        )
        total_nll += float(nll.item())
        total_tokens += int(targets.numel())

    avg_nll = total_nll / max(1, total_tokens)
    ppl = math.exp(min(avg_nll, 80.0))

    # Measure greedy generation throughput (decode tok/s)
    prompt = token_sequences[:1, : min(16, token_sequences.shape[1])].to(device=device, dtype=torch.long)
    # Short warmup so JIT kernels (e.g. Triton GEMV) and CUDA allocators aren't timed as decode latency
    if hasattr(model, "generate"):
        _ = model.generate(input_ids=prompt, max_new_tokens=2, do_sample=False, use_cache=True)
    else:
        _ = model(input_ids=prompt)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    if hasattr(model, "generate"):
        _ = model.generate(
            input_ids=prompt,
            max_new_tokens=gen_tokens,
            do_sample=False,
            use_cache=True,
        )
    else:
        cur = prompt
        for _ in range(gen_tokens):
            nxt = model(input_ids=cur).logits[:, -1:, :].argmax(dim=-1)
            cur = torch.cat([cur, nxt], dim=-1)
    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = max(1e-6, time.perf_counter() - t0)
    tok_per_sec = gen_tokens / elapsed

    ram_rss_mb = psutil.Process().memory_info().rss / (1024**2)
    cuda_peak_mb = (
        torch.cuda.max_memory_allocated(device) / (1024**2) if device.type == "cuda" else 0.0
    )

    return BenchmarkResult(
        perplexity=round(ppl, 4),
        avg_nll=round(avg_nll, 5),
        tokens_evaluated=total_tokens,
        decode_tok_per_sec=round(tok_per_sec, 2),
        ram_rss_mb=round(ram_rss_mb, 2),
        cuda_peak_mb=round(cuda_peak_mb, 2),
        model_param_mb=round(measure_model_footprint_mb(model), 3),
    )
