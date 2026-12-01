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
from airbit.train.blockwise import run_blockwise_distillation
from airbit.train.qat_trainer import run_offline_qat

app = typer.Typer(
    name="airbit",
    help="AirBit: AirLLM-style layer streaming + LittleBit-2 sub-1-bit LLM compression & distillation.",
    no_args_is_help=True,
)
console = Console()


def _load_token_sequences(
    model_id_or_dir: str,
    dataset_path: str | None,
    num_samples: int,
    seq_len: int,
    seed: int = 42,
) -> torch.Tensor:
    """Load calibration/training token sequences from a text/JSONL file or fallback synthetic tokens."""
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
        needed = num_samples * seq_len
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
        m_table.add_row("Recommended Strategy", budget.recommended_qat_strategy)
        console.print(m_table)


@app.command()
def convert(
    model_id: str = typer.Argument(..., help="HF repo ID or local safetensors directory (e.g. google/gemma-2-2b-it)."),
    out: str = typer.Option(..., "--out", "-o", help="Output directory for converted AirBit QAT checkpoint."),
    bpw: float = typer.Option(0.5, "--bpw", help="Target bits-per-weight for transformer linears (0.1 - 1.0)."),
    use_itq: bool = typer.Option(True, "--itq/--no-itq", help="Enable LittleBit-2 Joint-ITQ orthogonal rotation."),
    itq_iters: int = typer.Option(50, "--itq-iters", help="Joint-ITQ Procrustes iterations."),
    svid_iters: int = typer.Option(3, "--svid-iters", help="Dual-SVID alternating scale refinement iterations."),
    device: str = typer.Option("auto", "--device", help="Execution device: auto | cuda | cpu | mps."),
    dtype: str = typer.Option("bfloat16", "--dtype", help="Storage dtype for latent QAT weights."),
    boost_edges: float = typer.Option(0.0, "--boost-edges", help="Optional extra BPW for first and last layers."),
) -> None:
    """Stage 1-2: Stream teacher 1 layer at a time and initialize LittleBit-2 sub-1-bit weights."""
    cfg = CompressionConfig(
        model_id=model_id,
        output_dir=out,
        target_bpw=bpw,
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
        task_id = progress.add_task("Streaming LittleBit-2 conversion", total=None)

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
    num_samples: int = typer.Option(64, "--num-samples", help="Number of calibration sequences."),
    seq_len: int = typer.Option(256, "--seq-len", help="Tokens per calibration sequence."),
    batch_size: int = typer.Option(2, "--batch-size", help="Micro-batch size per block optimization step."),
    epochs: int = typer.Option(2, "--epochs", help="Optimization epochs per transformer block."),
    lr: float = typer.Option(2e-3, "--lr", help="Learning rate for block-wise distillation."),
    device: str = typer.Option("auto", "--device", help="Device: auto | cuda | cpu."),
    dtype: str = typer.Option("bfloat16", "--dtype", help="Compute dtype."),
) -> None:
    """Stage 3a: Streaming 1-block-at-a-time MSE + cosine activation distillation."""
    tokens = _load_token_sequences(teacher_id, dataset, num_samples=num_samples, seq_len=seq_len)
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
    top_k: int = typer.Option(64, "--top-k", help="Number of top teacher logits to cache per token."),
    num_samples: int = typer.Option(64, "--num-samples", help="Number of sequences to cache."),
    seq_len: int = typer.Option(256, "--seq-len", help="Sequence length."),
    shard_size: int = typer.Option(16, "--shard-size", help="Sequences processed per streaming teacher pass."),
    micro_batch_size: int = typer.Option(2, "--micro-batch", help="Micro-batch size inside each layer."),
    device: str = typer.Option("auto", "--device", help="Device: auto | cuda | cpu."),
    dtype: str = typer.Option("bfloat16", "--dtype", help="Compute dtype."),
) -> None:
    """Stage 3b: Single-pass streaming extraction of offline top-K teacher logits to SSD."""
    tokens = _load_token_sequences(teacher_id, dataset, num_samples=num_samples, seq_len=seq_len)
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
    use_8bit_adam: bool = typer.Option(False, "--use-8bit-adam", help="Use bitsandbytes 8-bit AdamW on CUDA."),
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
        use_8bit_adam=use_8bit_adam,
        gradient_checkpointing=grad_ckpt,
        device=device,
        dtype=dtype,
    )

    def on_step(step: int, stats: dict[str, float]) -> None:
        if step == 1 or step % max(1, max_steps // 10) == 0 or step == max_steps:
            console.print(
                f"step {step}/{max_steps} | loss={stats['loss']:.4f} "
                f"(kl={stats['kl_loss']:.4f}, ce={stats['ce_loss']:.4f})"
            )

    summary = run_offline_qat(cfg, on_step_done=on_step)
    console.print(f"[bold green]Offline QAT complete![/bold green] {summary}")


@app.command()
def pack(
    student: str = typer.Argument(..., help="AirBit QAT checkpoint directory."),
    out: str = typer.Option(..., "--out", "-o", help="Output directory for compact bit-packed checkpoint."),
) -> None:
    """Stage 5: Bit-pack binary U, V latent factors into compact uint8 .airbit safetensors."""
    stats = pack_airbit_checkpoint(student, out)
    console.print(f"[bold green]Packed checkpoint saved to {out}![/bold green]")
    console.print(stats)


@app.command()
def bench(
    checkpoint: str = typer.Argument(..., help="AirBit checkpoint directory (QAT or packed)."),
    dataset: str | None = typer.Option(None, "--dataset", "-d", help="Optional text/JSONL eval file."),
    num_samples: int = typer.Option(8, "--num-samples", help="Number of eval sequences."),
    seq_len: int = typer.Option(128, "--seq-len", help="Sequence length for perplexity."),
    gen_tokens: int = typer.Option(32, "--gen-tokens", help="Tokens to generate for tok/s measurement."),
    device: str = typer.Option("auto", "--device", help="Device: auto | cuda | cpu."),
    dtype: str = typer.Option("bfloat16", "--dtype", help="Compute dtype."),
) -> None:
    """Benchmark perplexity, memory footprint, and generation tok/s of an AirBit model."""
    dev = resolve_device(device)
    model = load_airbit_causal_lm(checkpoint, device=dev, dtype=dtype)
    tokens = _load_token_sequences(checkpoint, dataset, num_samples=num_samples, seq_len=seq_len)
    res = evaluate_causal_lm(model, tokens, device=dev, gen_tokens=gen_tokens)

    table = Table(title=f"AirBit Benchmark: {checkpoint}")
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
    device: str = typer.Option("auto", "--device", help="Device: auto | cuda | cpu."),
    dtype: str = typer.Option("bfloat16", "--dtype", help="Compute dtype."),
) -> None:
    """Interactive CLI chat playground using an AirBit-compressed Gemma model."""
    from transformers import AutoTokenizer

    dev = resolve_device(device)
    console.print(f"Loading AirBit model from [bold]{checkpoint}[/bold] on {dev}...")
    tokenizer = AutoTokenizer.from_pretrained(checkpoint)
    model = load_airbit_causal_lm(checkpoint, device=dev, dtype=dtype)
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


if __name__ == "__main__":
    app()
