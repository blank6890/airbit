"""AirBit CLI: Low-VRAM streaming sub-1-bit LLM compression and distillation."""

from __future__ import annotations

import json
from pathlib import Path

import torch
import typer
from rich.console import Console
from rich.progress import BarColumn, Progress, SpinnerColumn, TextColumn, TimeElapsedColumn
from rich.table import Table

from airbit.core.config import CompressionConfig, DistillConfig, QATConfig
from airbit.core.hardware import detect_hardware, estimate_job_budget, resolve_device
from airbit.eval.benchmark import evaluate_causal_lm
from airbit.io.logit_cache import extract_teacher_logits_streaming
from airbit.io.model_io import load_airbit_causal_lm, pack_airbit_checkpoint, stream_convert_model
from airbit.io.streamer import SafetensorsLayerStreamer
from airbit.quant.imatrix import collect_imatrix_streaming
from airbit.runtime import benchmark_cpu_kernel, build_cpu_kernel, get_runtime_status
from airbit.train.blockwise import run_blockwise_distillation
from airbit.train.qat_trainer import run_offline_qat

app = typer.Typer(
    name="airbit",
    help="AirBit: AirLLM-style layer streaming + LittleBit-2 / AirBit-IQ LLM compression & distillation.",
    no_args_is_help=True,
)
console = Console()


def _parse_hf_dataset_spec(hf_dataset: str) -> tuple[str, str | None, str]:
    """Parse 'repo', 'repo:config', or 'repo:config:split' into (repo, config, split)."""
    parts = [p.strip() for p in hf_dataset.split(":")]
    repo = parts[0]
    if not repo:
        raise ValueError(f"Invalid --hf-dataset spec: {hf_dataset!r}")
    config_name = parts[1] if len(parts) >= 2 and parts[1] else None
    split = parts[2] if len(parts) >= 3 and parts[2] else "train"
    return repo, config_name, split


def _load_token_sequences(
    model_id_or_dir: str,
    dataset_path: str | None,
    num_samples: int,
    seq_len: int,
    seed: int = 42,
    hf_dataset: str | None = None,
) -> torch.Tensor:
    """Load calibration/training token sequences from a streaming HF dataset, local file, or synthetic fallback."""
    needed = num_samples * seq_len

    if hf_dataset is not None:
        from datasets import load_dataset
        from transformers import AutoTokenizer

        repo, config_name, split = _parse_hf_dataset_spec(hf_dataset)
        tokenizer = AutoTokenizer.from_pretrained(model_id_or_dir)
        ds_kwargs: dict[str, object] = {"split": split, "streaming": True}
        if config_name is not None:
            ds = load_dataset(repo, config_name, **ds_kwargs)
        else:
            ds = load_dataset(repo, **ds_kwargs)

        ids: list[int] = []
        eos_id = getattr(tokenizer, "eos_token_id", None)
        for row in ds:
            if not isinstance(row, dict):
                continue
            txt = row.get("text") or row.get("content") or row.get("prompt") or ""
            if not txt:
                for val in row.values():
                    if isinstance(val, str) and val.strip():
                        txt = val
                        break
            if not isinstance(txt, str) or not txt.strip():
                continue
            encoded = tokenizer.encode(txt, add_special_tokens=False)
            if not encoded:
                continue
            ids.extend(encoded)
            if eos_id is not None and len(ids) < needed:
                ids.append(int(eos_id))
            if len(ids) >= needed:
                break

        if not ids:
            raise RuntimeError(f"No text tokens found in streaming HF dataset {hf_dataset!r}")
        if len(ids) < needed:
            reps = (needed // len(ids)) + 1
            ids = (ids * reps)[:needed]
        else:
            ids = ids[:needed]
        return torch.tensor(ids, dtype=torch.long).view(num_samples, seq_len)

    if dataset_path is not None:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(model_id_or_dir)
        path = Path(dataset_path)
        texts: list[str] = []
        if path.suffix.lower() == ".jsonl":
            for line in path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                row = json.loads(line)
                txt = row.get("text") or row.get("content") or row.get("prompt") or ""
                if txt:
                    texts.append(txt)
        else:
            texts = [path.read_text(encoding="utf-8")]

        joined = "\n\n".join(texts)
        ids = tokenizer.encode(joined, add_special_tokens=False)
        if len(ids) < needed:
            reps = (needed // max(1, len(ids))) + 1
            ids = (ids * reps)[:needed]
        else:
            ids = ids[:needed]
        return torch.tensor(ids, dtype=torch.long).view(num_samples, seq_len)

    # Fallback: synthetic random token IDs bounded by model vocab size (useful for quick smoke tests)
    from transformers import AutoConfig

    cfg = AutoConfig.from_pretrained(model_id_or_dir)
    text_cfg = getattr(cfg, "text_config", cfg)
    vocab_size = int(getattr(text_cfg, "vocab_size", 32000))
    gen = torch.Generator().manual_seed(seed)
    return torch.randint(1, max(2, vocab_size - 1), (num_samples, seq_len), generator=gen, dtype=torch.long)


@app.command()
def inspect(
    model_id: str | None = typer.Argument(None, help="Optional local HF checkpoint path or repo ID."),
    bpw: float = typer.Option(0.5, "--bpw", help="Target bits-per-weight for budget planning."),
) -> None:
    """Inspect local hardware capabilities and estimate memory/disk budgets."""
    hw = detect_hardware()

    hw_table = Table(title="Local Hardware Profile", show_header=True)
    hw_table.add_column("Property", style="cyan")
    hw_table.add_column("Value", style="green")
    hw_table.add_row("OS", hw.os_name)
    hw_table.add_row("CPU", f"{hw.cpu_model} ({hw.cpu_cores_physical}P / {hw.cpu_cores_logical}L)")
    hw_table.add_row("SIMD Flags", ", ".join(hw.simd_flags) or "none detected")
    hw_table.add_row("System RAM", f"{hw.ram_available_gb:.1f} GB free / {hw.ram_total_gb:.1f} GB total")
    hw_table.add_row("Free Disk", f"{hw.disk_free_gb:.1f} GB")
    if hw.cuda_available:
        hw_table.add_row("CUDA GPU", f"{hw.cuda_device_name} ({hw.cuda_vram_total_gb:.1f} GB VRAM)")
    else:
        hw_table.add_row("CUDA GPU", "Not available (CPU/edge mode; use Colab Pro for fast QAT)")
    hw_table.add_row("Recommended Device / Dtype", f"{hw.recommended_device} / {hw.recommended_dtype}")
    rt = get_runtime_status(auto_build_cpu=False)
    triton_str = f"ready (v{rt['triton']['triton_version']})" if rt["triton"]["available"] else "unavailable"
    cpu_simd = rt["cpu_simd"]
    if cpu_simd["available"]:
        simd_str = f"{cpu_simd['active_exact_isa']} (vnni={cpu_simd['active_vnni_isa']}, omp={cpu_simd['openmp_max_threads']}t)"
    else:
        simd_str = "not built (run `airbit build-kernels`)"
    hw_table.add_row("Triton CUDA Kernel", triton_str)
    hw_table.add_row("Native CPU SIMD Kernel", simd_str)
    console.print(hw_table)

    if model_id is not None:
        streamer = SafetensorsLayerStreamer(model_id)
        params = streamer.estimate_total_params()
        params_b = params / 1e9
        budget = estimate_job_budget(
            hw=hw,
            params_billions=params_b,
            num_layers=streamer.adapter.num_layers,
            target_bpw=bpw,
        )

        m_table = Table(title=f"AirBit Budget Estimate: {model_id} @ {bpw} BPW")
        m_table.add_column("Metric", style="cyan")
        m_table.add_column("Estimate", style="magenta")
        m_table.add_row("Detected Family", streamer.adapter.family_name)
        m_table.add_row("Weight Prefix", streamer.adapter.base_prefix)
        m_table.add_row("Total Parameters", f"{params_b:.2f}B ({streamer.adapter.num_layers} layers)")
        m_table.add_row("FP16 Teacher Size", f"{budget.fp16_teacher_gb:.2f} GB")
        m_table.add_row("1 Streamed Layer (FP16)", f"{budget.single_layer_fp16_gb:.2f} GB")
        m_table.add_row("Est. Packed Output Size", f"{budget.packed_output_gb:.2f} GB")
        m_table.add_row("Stage 2 Convert Peak Mem", f"{budget.stage2_peak_mem_gb:.2f} GB")
        m_table.add_row("Stage 3a Blockwise Peak Mem", f"{budget.stage3a_blockwise_peak_mem_gb:.2f} GB")
        m_table.add_row("Stage 4 Full-GPU QAT Mem", f"{budget.stage4_qat_full_gpu_mem_gb:.2f} GB")
        m_table.add_row(
            "Stage 4 CPU-Offload QAT Mem",
            f"{budget.stage4_qat_cpu_offload_gpu_mem_gb:.2f} GB VRAM + {budget.stage4_qat_cpu_offload_ram_gb:.1f} GB RAM",
        )
        m_table.add_row("Recommended Strategy", budget.recommended_qat_strategy)
        console.print(m_table)


@app.command()
def imatrix(
    model_id: str = typer.Argument(..., help="HF repo ID or local safetensors directory."),
    out: str = typer.Option(..., "--out", "-o", help="Output .safetensors path or directory for imatrix."),
    dataset: str | None = typer.Option(None, "--dataset", "-d", help="Optional text/JSONL calibration dataset."),
    hf_dataset: str | None = typer.Option(
        None,
        "--hf-dataset",
        help="Optional streaming HF dataset (format: 'repo', 'repo:config', or 'repo:config:split').",
    ),
    num_samples: int = typer.Option(64, "--num-samples", help="Number of calibration sequences."),
    seq_len: int = typer.Option(256, "--seq-len", help="Tokens per calibration sequence."),
    batch_size: int = typer.Option(4, "--batch-size", help="Micro-batch size per streamed layer."),
    device: str = typer.Option("auto", "--device", help="Device: auto | cuda | cpu | mps."),
    dtype: str = typer.Option("bfloat16", "--dtype", help="Compute dtype."),
) -> None:
    """Stage 0: Stream teacher 1 layer at a time to collect per-channel E(x^2) activation imatrix."""
    tokens = _load_token_sequences(
        model_id,
        dataset,
        num_samples=num_samples,
        seq_len=seq_len,
        hf_dataset=hf_dataset,
    )

    with Progress(
        SpinnerColumn(),
        TextColumn("[bold magenta]{task.description}"),
        BarColumn(),
        TextColumn("{task.completed}/{task.total}"),
        TimeElapsedColumn(),
        console=console,
    ) as progress:
        task_id = progress.add_task("Streaming activation imatrix", total=None)

        def on_layer(idx: int, total: int, metrics: dict) -> None:
            if progress.tasks[0].total is None:
                progress.update(task_id, total=total)
            mean_imp = metrics.get("mean_importance", "?")
            progress.update(
                task_id,
                completed=idx + 1,
                description=f"Layer {idx + 1}/{total} | mean_E[x^2]={mean_imp}",
            )

        summary = collect_imatrix_streaming(
            model_id=model_id,
            token_sequences=tokens,
            out_path=out,
            batch_size=batch_size,
            device=device,
            dtype=dtype,
            on_layer_done=on_layer,
        )

    console.print(f"[bold green]Imatrix collection complete![/bold green] {summary}")


@app.command()
def convert(
    model_id: str = typer.Argument(..., help="HF repo ID or local safetensors directory (e.g. google/gemma-2-2b-it)."),
    out: str = typer.Option(..., "--out", "-o", help="Output directory for converted AirBit QAT checkpoint."),
    bpw: float = typer.Option(0.5, "--bpw", help="Target bits-per-weight for transformer linears (0.1 - 4.0)."),
    preset: str = typer.Option(
        "littlebit",
        "--preset",
        help="Quantization preset: littlebit | hybrid_3gb | hybrid_compact.",
    ),
    imatrix: str | None = typer.Option(
        None,
        "--imatrix",
        help="Optional path to imatrix.safetensors (or directory) for activation-weighted init.",
    ),
    group_size: int = typer.Option(64, "--group-size", help="Group size for GroupQuantLinear projections."),
    lora_rank: int = typer.Option(0, "--lora-rank", help="Optional LoRA residual adapter rank (0 = disabled)."),
    use_itq: bool = typer.Option(True, "--itq/--no-itq", help="Enable LittleBit-2 Joint-ITQ orthogonal rotation."),
    itq_iters: int = typer.Option(50, "--itq-iters", help="Joint-ITQ Procrustes iterations."),
    svid_iters: int = typer.Option(3, "--svid-iters", help="Dual-SVID alternating scale refinement iterations."),
    device: str = typer.Option("auto", "--device", help="Execution device: auto | cuda | cpu | mps."),
    dtype: str = typer.Option("bfloat16", "--dtype", help="Storage dtype for latent QAT weights."),
    boost_edges: float = typer.Option(0.0, "--boost-edges", help="Optional extra BPW for first and last layers."),
) -> None:
    """Stage 1-2: Stream teacher 1 layer at a time and initialize LittleBit-2 / AirBit-IQ hybrid weights."""
    cfg = CompressionConfig(
        model_id=model_id,
        output_dir=out,
        target_bpw=bpw,
        quant_preset=preset,
        imatrix_path=imatrix,
        group_size=group_size,
        lora_rank=lora_rank,
        use_itq=use_itq,
        itq_iters=itq_iters,
        svid_iters=svid_iters,
        device=device,
        storage_dtype=dtype,
        sensitive_layer_bpw_boost=boost_edges,
    )

    with Progress(
        SpinnerColumn(),
        TextColumn("[bold blue]{task.description}"),
        BarColumn(),
        TextColumn("{task.completed}/{task.total}"),
        TimeElapsedColumn(),
        console=console,
    ) as progress:
        task_id = progress.add_task(f"Streaming conversion ({preset})", total=None)

        def on_layer(idx: int, total: int, metrics: dict) -> None:
            if progress.tasks[0].total is None:
                progress.update(task_id, total=total)
            err_after = metrics.get("mean_rel_err_after_itq", "?")
            progress.update(
                task_id,
                completed=idx + 1,
                description=f"Layer {idx + 1}/{total} | rel_err={err_after}",
            )

        summary = stream_convert_model(cfg, on_layer_done=on_layer)

    console.print(f"[bold green]Conversion complete![/bold green] {summary}")


@app.command()
def distill(
    teacher_id: str = typer.Argument(..., help="Teacher HF model ID or local path."),
    student: str = typer.Option(..., "--student", "-s", help="Converted AirBit QAT checkpoint directory."),
    out: str = typer.Option(..., "--out", "-o", help="Output directory for block-wise distilled checkpoint."),
    dataset: str | None = typer.Option(None, "--dataset", "-d", help="Optional text/JSONL calibration dataset."),
    hf_dataset: str | None = typer.Option(
        None,
        "--hf-dataset",
        help="Optional streaming HF dataset (format: 'repo', 'repo:config', or 'repo:config:split').",
    ),
    num_samples: int = typer.Option(64, "--num-samples", help="Number of calibration sequences."),
    seq_len: int = typer.Option(256, "--seq-len", help="Tokens per calibration sequence."),
    batch_size: int = typer.Option(2, "--batch-size", help="Micro-batch size per block optimization step."),
    epochs: int = typer.Option(2, "--epochs", help="Optimization epochs per transformer block."),
    lr: float = typer.Option(2e-3, "--lr", help="Learning rate for block-wise distillation."),
    block_delta_loss: bool = typer.Option(
        True,
        "--block-delta-loss/--no-block-delta-loss",
        help="Measure loss on each block's residual update (off = legacy full-output loss).",
    ),
    device: str = typer.Option("auto", "--device", help="Device: auto | cuda | cpu."),
    dtype: str = typer.Option("bfloat16", "--dtype", help="Compute dtype."),
) -> None:
    """Stage 3a: Streaming 1-block-at-a-time MSE + cosine activation distillation."""
    tokens = _load_token_sequences(
        teacher_id,
        dataset,
        num_samples=num_samples,
        seq_len=seq_len,
        hf_dataset=hf_dataset,
    )
    cfg = DistillConfig(
        teacher_model_id=teacher_id,
        student_dir=student,
        output_dir=out,
        dataset_path=dataset,
        num_samples=num_samples,
        seq_len=seq_len,
        batch_size=batch_size,
        epochs_per_block=epochs,
        lr=lr,
        loss_on_block_delta=block_delta_loss,
        device=device,
        dtype=dtype,
    )

    with Progress(
        SpinnerColumn(),
        TextColumn("[bold cyan]{task.description}"),
        BarColumn(),
        TextColumn("{task.completed}/{task.total}"),
        TimeElapsedColumn(),
        console=console,
    ) as progress:
        task_id = progress.add_task("Block-wise streaming distillation", total=None)

        def on_layer(idx: int, total: int, metrics: dict) -> None:
            if progress.tasks[0].total is None:
                progress.update(task_id, total=total)
            lb = metrics.get("loss_before", "?")
            la = metrics.get("loss_after", "?")
            progress.update(
                task_id,
                completed=idx + 1,
                description=f"Block {idx + 1}/{total} | loss {lb} -> {la}",
            )

        summary = run_blockwise_distillation(cfg, token_sequences=tokens, on_layer_done=on_layer)

    console.print(f"[bold green]Block-wise distillation complete![/bold green] {summary}")


@app.command("cache-logits")
def cache_logits(
    teacher_id: str = typer.Argument(..., help="Teacher HF model ID or local path."),
    out: str = typer.Option(..., "--out", "-o", help="Output directory for zstd top-K teacher logit shards."),
    dataset: str | None = typer.Option(None, "--dataset", "-d", help="Optional text/JSONL training dataset."),
    hf_dataset: str | None = typer.Option(
        None,
        "--hf-dataset",
        help="Optional streaming HF dataset (format: 'repo', 'repo:config', or 'repo:config:split').",
    ),
    top_k: int = typer.Option(64, "--top-k", help="Number of top teacher logits to cache per token."),
    num_samples: int = typer.Option(64, "--num-samples", help="Number of sequences to cache."),
    seq_len: int = typer.Option(256, "--seq-len", help="Sequence length."),
    shard_size: int = typer.Option(16, "--shard-size", help="Sequences processed per streaming teacher pass."),
    micro_batch_size: int = typer.Option(2, "--micro-batch", help="Micro-batch size inside each layer."),
    device: str = typer.Option("auto", "--device", help="Device: auto | cuda | cpu."),
    dtype: str = typer.Option("bfloat16", "--dtype", help="Compute dtype."),
) -> None:
    """Stage 3b: Single-pass streaming extraction of offline top-K teacher logits to SSD."""
    tokens = _load_token_sequences(
        teacher_id,
        dataset,
        num_samples=num_samples,
        seq_len=seq_len,
        hf_dataset=hf_dataset,
    )
    console.print(f"Streaming teacher [bold]{teacher_id}[/bold] to cache top-{top_k} logits...")
    summary = extract_teacher_logits_streaming(
        teacher_model_id=teacher_id,
        token_sequences=tokens,
        cache_dir=out,
        top_k=top_k,
        shard_size=shard_size,
        micro_batch_size=micro_batch_size,
        device=device,
        dtype=dtype,
    )
    console.print(f"[bold green]Logit cache ready![/bold green] {summary}")


@app.command()
def qat(
    student: str = typer.Option(..., "--student", "-s", help="AirBit QAT student checkpoint directory."),
    cache: str = typer.Option(..., "--cache", "-c", help="Offline top-K logit cache directory."),
    out: str = typer.Option(..., "--out", "-o", help="Output directory for QAT-trained checkpoint."),
    max_steps: int = typer.Option(100, "--max-steps", help="Optimizer update steps."),
    lr: float = typer.Option(5e-4, "--lr", help="QAT learning rate."),
    batch_size: int = typer.Option(1, "--batch-size", help="Micro-batch size."),
    grad_accum: int = typer.Option(4, "--grad-accum", help="Gradient accumulation steps."),
    chunk_size: int = typer.Option(128, "--chunk-size", help="Sequence chunk size for chunked KL loss."),
    kd_tail_bucket: bool = typer.Option(
        True,
        "--kd-tail-bucket/--no-kd-tail-bucket",
        help="KL over teacher top-K plus a merged 'rest' bucket (off = legacy top-K re-normalization).",
    ),
    freeze_embeddings: bool = typer.Option(
        True,
        "--freeze-embeddings/--no-freeze-embeddings",
        help="Freeze embed_tokens and lm_head during QAT to save VRAM and prevent vocab overfitting.",
    ),
    train_mode: str = typer.Option(
        "full",
        "--train-mode",
        help="Trainable parameter subset: full | scales | lora.",
    ),
    lora_rank: int = typer.Option(0, "--lora-rank", help="LoRA adapter rank (used when --train-mode lora or >0)."),
    lr_schedule: str = typer.Option("cosine", "--lr-schedule", help="LR schedule: cosine | constant."),
    warmup_ratio: float = typer.Option(0.05, "--warmup-ratio", help="Linear warmup fraction of max_steps."),
    tau_start: float = typer.Option(1.0, "--tau-start", help="Initial SmoothSign STE temperature."),
    tau_end: float = typer.Option(4.0, "--tau-end", help="Final SmoothSign STE temperature."),
    use_8bit_adam: bool = typer.Option(False, "--use-8bit-adam", help="Use bitsandbytes 8-bit AdamW on CUDA."),
    cpu_offload_optimizer: bool = typer.Option(
        False,
        "--cpu-offload-optimizer/--no-cpu-offload-optimizer",
        help="Offload AdamW FP32 states & gradients layer-wise to CPU RAM (0 optimizer VRAM).",
    ),
    grad_ckpt: bool = typer.Option(True, "--grad-ckpt/--no-grad-ckpt", help="Enable gradient checkpointing."),
    device: str = typer.Option("auto", "--device", help="Device: auto | cuda | cpu."),
    dtype: str = typer.Option("bfloat16", "--dtype", help="Compute dtype."),
) -> None:
    """Stage 4: End-to-end low-memory QAT against cached offline top-K teacher logits."""
    cfg = QATConfig(
        student_dir=student,
        logit_cache_dir=cache,
        output_dir=out,
        max_steps=max_steps,
        lr=lr,
        batch_size=batch_size,
        grad_accum_steps=grad_accum,
        chunk_size=chunk_size,
        kd_tail_bucket=kd_tail_bucket,
        freeze_embeddings=freeze_embeddings,
        train_mode=train_mode,
        lora_rank=lora_rank,
        lr_schedule=lr_schedule,
        warmup_ratio=warmup_ratio,
        tau_start=tau_start,
        tau_end=tau_end,
        use_8bit_adam=use_8bit_adam,
        cpu_offload_optimizer=cpu_offload_optimizer,
        gradient_checkpointing=grad_ckpt,
        device=device,
        dtype=dtype,
    )

    def on_step(step: int, stats: dict[str, float]) -> None:
        if step == 1 or step % max(1, max_steps // 10) == 0 or step == max_steps:
            console.print(
                f"step {step}/{max_steps} | loss={stats['loss']:.4f} "
                f"(kl={stats['kl_loss']:.4f}, ce={stats['ce_loss']:.4f}) "
                f"| lr={stats.get('lr', lr):.2e} | tau={stats.get('smooth_tau', tau_start):.2f}"
            )

    summary = run_offline_qat(cfg, on_step_done=on_step)
    console.print(f"[bold green]Offline QAT complete![/bold green] {summary}")


@app.command()
def pack(
    student: str = typer.Argument(..., help="AirBit QAT checkpoint directory."),
    out: str = typer.Option(..., "--out", "-o", help="Output directory for compact bit-packed checkpoint."),
    embed_bits: int = typer.Option(
        16,
        "--embed-bits",
        help="Bit-width for embed_tokens & lm_head: 16 (FP16/BF16) | 8 (INT8) | 4 (INT4).",
    ),
    embed_group_size: int = typer.Option(
        64,
        "--embed-group-size",
        help="Group size when quantizing embed_tokens & lm_head with --embed-bits 4.",
    ),
) -> None:
    """Stage 5: Bit-pack quantized transformer blocks (and optional INT4/INT8 embeddings/LM head)."""
    stats = pack_airbit_checkpoint(
        student,
        out,
        embed_bits=embed_bits,
        embed_group_size=embed_group_size,
    )
    console.print(f"[bold green]Packed checkpoint saved to {out}![/bold green]")
    console.print(stats)


@app.command()
def bench(
    checkpoint: str = typer.Argument(..., help="AirBit checkpoint directory (QAT or packed)."),
    dataset: str | None = typer.Option(None, "--dataset", "-d", help="Optional text/JSONL eval file."),
    hf_dataset: str | None = typer.Option(
        None,
        "--hf-dataset",
        help="Optional streaming HF eval dataset (format: 'repo', 'repo:config', or 'repo:config:split').",
    ),
    num_samples: int = typer.Option(8, "--num-samples", help="Number of eval sequences."),
    seq_len: int = typer.Option(128, "--seq-len", help="Sequence length for perplexity."),
    gen_tokens: int = typer.Option(32, "--gen-tokens", help="Tokens to generate for tok/s measurement."),
    backend: str = typer.Option("auto", "--backend", help="Packed kernel backend: auto | cpu | cpu_vnni | triton | torch."),
    device: str = typer.Option("auto", "--device", help="Device: auto | cuda | cpu."),
    dtype: str = typer.Option("bfloat16", "--dtype", help="Compute dtype."),
) -> None:
    """Benchmark perplexity, memory footprint, and generation tok/s of an AirBit model."""
    dev = resolve_device(device)
    model = load_airbit_causal_lm(checkpoint, device=dev, dtype=dtype, runtime_backend=backend)
    tokens = _load_token_sequences(
        checkpoint,
        dataset,
        num_samples=num_samples,
        seq_len=seq_len,
        hf_dataset=hf_dataset,
    )
    res = evaluate_causal_lm(model, tokens, device=dev, gen_tokens=gen_tokens)

    table = Table(title=f"AirBit Benchmark: {checkpoint} (backend={backend})")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", style="green")
    table.add_row("Perplexity", f"{res.perplexity:.4f} (NLL={res.avg_nll:.4f})")
    table.add_row("Decode Speed", f"{res.decode_tok_per_sec:.2f} tok/s")
    table.add_row("Model Weight Footprint", f"{res.model_param_mb:.2f} MB")
    table.add_row("Process RAM RSS", f"{res.ram_rss_mb:.1f} MB")
    if res.cuda_peak_mb > 0:
        table.add_row("Peak CUDA VRAM", f"{res.cuda_peak_mb:.1f} MB")
    console.print(table)


@app.command()
def chat(
    checkpoint: str = typer.Argument(..., help="AirBit checkpoint directory (QAT or packed)."),
    max_new_tokens: int = typer.Option(128, "--max-new-tokens", help="Maximum generated tokens per turn."),
    backend: str = typer.Option("auto", "--backend", help="Packed kernel backend: auto | cpu | cpu_vnni | triton | torch."),
    device: str = typer.Option("auto", "--device", help="Device: auto | cuda | cpu."),
    dtype: str = typer.Option("bfloat16", "--dtype", help="Compute dtype."),
) -> None:
    """Interactive CLI chat playground using an AirBit-compressed Gemma model."""
    from transformers import AutoTokenizer

    dev = resolve_device(device)
    console.print(f"Loading AirBit model from [bold]{checkpoint}[/bold] on {dev} (backend={backend})...")
    tokenizer = AutoTokenizer.from_pretrained(checkpoint)
    model = load_airbit_causal_lm(checkpoint, device=dev, dtype=dtype, runtime_backend=backend)
    model.eval()

    console.print("[bold green]Ready! Type 'exit' or Ctrl+C to quit.[/bold green]")
    while True:
        try:
            prompt = console.input("[bold cyan]You>[/bold cyan] ")
        except (KeyboardInterrupt, EOFError):
            break
        if prompt.strip().lower() in ("exit", "quit"):
            break
        inputs = tokenizer(prompt, return_tensors="pt").to(dev)
        with torch.no_grad():
            output_ids = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=0.7,
                top_p=0.9,
            )
        reply = tokenizer.decode(output_ids[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True)
        console.print(f"[bold magenta]AirBit>[/bold magenta] {reply}")


@app.command("build-kernels")
def build_kernels(
    force: bool = typer.Option(False, "--force", help="Force recompile native C++20 SIMD extension."),
    run_bench: bool = typer.Option(True, "--bench/--no-bench", help="Run a quick GEMV micro-benchmark after building."),
) -> None:
    """Compile the native C++20/pybind11 CPU SIMD packed GEMV kernel and report speedup."""
    so_path = build_cpu_kernel(force=force)
    console.print(f"[bold green]Native C++20 SIMD kernel ready:[/bold green] {so_path}")
    rt = get_runtime_status(auto_build_cpu=False)
    console.print(f"Active SIMD ISA: [bold cyan]{rt['cpu_simd']}[/bold cyan]")

    if run_bench:
        res = benchmark_cpu_kernel(in_features=2048, out_features=2048, rank=512, batch_tokens=1, iters=25)
        table = Table(title="Packed GEMV Micro-Benchmark (M=1, 2048x2048, rank=512)")
        table.add_column("Backend", style="cyan")
        table.add_column("Latency", style="green")
        table.add_column("Speedup", style="magenta")
        table.add_row("PyTorch Unpack", f"{res['torch_ms']:.3f} ms", "1.00x")
        if "simd_ms" in res:
            table.add_row(
                f"C++20 SIMD ({res['simd_info']['active_exact_isa']})",
                f"{res['simd_ms']:.3f} ms",
                f"{res['speedup_vs_torch']:.2f}x",
            )
        if "vnni_ms" in res:
            table.add_row(
                "C++20 AVX-VNNI (INT8)",
                f"{res['vnni_ms']:.3f} ms",
                f"{res['vnni_speedup_vs_torch']:.2f}x (rel_err={res['vnni_rel_err']})",
            )
        console.print(table)


@app.command()
def studio(
    host: str = typer.Option("127.0.0.1", "--host", help="Bind address (default localhost only)."),
    port: int = typer.Option(8765, "--port", "-p", help="Port for AirBit Local Web Studio."),
    workdir: str = typer.Option(".", "--workdir", "-w", help="Workspace directory scanned for checkpoints."),
) -> None:
    """Launch the Phase 5 Local Web Studio dashboard (FastAPI + live VRAM/loss charts + chat)."""
    try:
        import uvicorn

        from airbit.studio import create_studio_app
    except ImportError as exc:
        console.print(
            '[bold red]AirBit Studio requires FastAPI and Uvicorn.[/bold red]\n'
            'Install with: [cyan]pip install "airbit[studio]"[/cyan]'
        )
        raise typer.Exit(code=1) from exc

    app_instance = create_studio_app(workdir=workdir)
    console.print(f"[bold green]Launching AirBit Studio[/bold green] at [cyan]http://{host}:{port}[/cyan]")
    uvicorn.run(app_instance, host=host, port=port, log_level="info")


if __name__ == "__main__":
    app()
