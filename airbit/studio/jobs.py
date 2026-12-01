"""Background pipeline job runner, live RAM/VRAM telemetry, and chat model cache for AirBit Studio."""

from __future__ import annotations

import json
import threading
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

import psutil
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from airbit.core.config import CompressionConfig, DistillConfig, QATConfig
from airbit.core.hardware import resolve_device, resolve_dtype
from airbit.eval.benchmark import evaluate_causal_lm, measure_model_footprint_mb
from airbit.io.logit_cache import extract_teacher_logits_streaming
from airbit.io.model_io import load_airbit_causal_lm, pack_airbit_checkpoint, stream_convert_model
from airbit.io.streamer import evict_memory
from airbit.runtime import set_model_runtime_backend
from airbit.train.blockwise import run_blockwise_distillation
from airbit.train.qat_trainer import run_offline_qat


def sample_memory_telemetry() -> dict[str, Any]:
    """Capture a lightweight snapshot of host RAM, process RSS, and CUDA VRAM."""
    vm = psutil.virtual_memory()
    rss_mb = psutil.Process().memory_info().rss / (1024**2)
    cuda_avail = torch.cuda.is_available()
    cuda_alloc_mb = 0.0
    cuda_reserved_mb = 0.0
    cuda_peak_mb = 0.0
    cuda_total_gb = 0.0
    if cuda_avail:
        props = torch.cuda.get_device_properties(0)
        cuda_total_gb = props.total_memory / (1024**3)
        cuda_alloc_mb = torch.cuda.memory_allocated(0) / (1024**2)
        cuda_reserved_mb = torch.cuda.memory_reserved(0) / (1024**2)
        cuda_peak_mb = torch.cuda.max_memory_allocated(0) / (1024**2)

    return {
        "ts": round(time.time(), 3),
        "ram_used_gb": round((vm.total - vm.available) / (1024**3), 2),
        "ram_total_gb": round(vm.total / (1024**3), 2),
        "ram_percent": round(vm.percent, 1),
        "process_rss_mb": round(rss_mb, 1),
        "cuda_available": cuda_avail,
        "cuda_alloc_mb": round(cuda_alloc_mb, 1),
        "cuda_reserved_mb": round(cuda_reserved_mb, 1),
        "cuda_peak_mb": round(cuda_peak_mb, 1),
        "cuda_total_gb": round(cuda_total_gb, 2),
    }


def load_studio_token_sequences(
    model_id_or_dir: str,
    dataset_path: str | None,
    num_samples: int,
    seq_len: int,
    seed: int = 42,
) -> torch.Tensor:
    """Load calibration/eval token sequences from file or synthetic fallback."""
    if dataset_path:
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

    from transformers import AutoConfig

    cfg = AutoConfig.from_pretrained(model_id_or_dir)
    text_cfg = getattr(cfg, "text_config", cfg)
    vocab_size = int(getattr(text_cfg, "vocab_size", 32000))
    gen = torch.Generator().manual_seed(seed)
    return torch.randint(1, max(2, vocab_size - 1), (num_samples, seq_len), generator=gen, dtype=torch.long)


@dataclass
class StudioJob:
    job_id: str
    stage: str
    status: str = "queued"  # queued | running | completed | failed
    params: dict[str, Any] = field(default_factory=dict)
    progress: int = 0
    total: int = 0
    metrics_history: list[dict[str, Any]] = field(default_factory=list)
    memory_history: list[dict[str, Any]] = field(default_factory=list)
    logs: list[str] = field(default_factory=list)
    summary: dict[str, Any] | None = None
    error: str | None = None
    created_at: float = field(default_factory=time.time)
    started_at: float | None = None
    finished_at: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class JobManager:
    """Thread-safe runner executing AirBit pipeline stages asynchronously with live telemetry."""

    def __init__(self, max_log_lines: int = 300, max_history_points: int = 600) -> None:
        self._lock = threading.Lock()
        self._jobs: dict[str, StudioJob] = {}
        self._max_log_lines = max_log_lines
        self._max_history_points = max_history_points

    def list_jobs(self) -> list[dict[str, Any]]:
        with self._lock:
            jobs = sorted(self._jobs.values(), key=lambda j: j.created_at, reverse=True)
            return [j.to_dict() for j in jobs]

    def get_job(self, job_id: str) -> dict[str, Any] | None:
        with self._lock:
            job = self._jobs.get(job_id)
            return job.to_dict() if job is not None else None

    def _log(self, job: StudioJob, msg: str) -> None:
        stamp = time.strftime("%H:%M:%S")
        line = f"[{stamp}] {msg}"
        with self._lock:
            job.logs.append(line)
            if len(job.logs) > self._max_log_lines:
                job.logs = job.logs[-self._max_log_lines :]

    def _record_memory(self, job: StudioJob) -> dict[str, Any]:
        snap = sample_memory_telemetry()
        with self._lock:
            job.memory_history.append(snap)
            if len(job.memory_history) > self._max_history_points:
                job.memory_history = job.memory_history[-self._max_history_points :]
        return snap

    def _record_metric(self, job: StudioJob, point: dict[str, Any], progress: int, total: int) -> None:
        with self._lock:
            job.progress = progress
            job.total = total
            job.metrics_history.append(point)
            if len(job.metrics_history) > self._max_history_points:
                job.metrics_history = job.metrics_history[-self._max_history_points :]

    def submit(
        self,
        stage: str,
        params: dict[str, Any],
        target_fn: Callable[[StudioJob], dict[str, Any]],
    ) -> dict[str, Any]:
        job_id = f"{stage}_{uuid.uuid4().hex[:8]}"
        job = StudioJob(job_id=job_id, stage=stage, params=params)
        with self._lock:
            self._jobs[job_id] = job

        def _worker() -> None:
            stop_ticker = threading.Event()
            with self._lock:
                job.status = "running"
                job.started_at = time.time()
            self._log(job, f"Started stage '{stage}'")
            self._record_memory(job)

            def _memory_ticker() -> None:
                while not stop_ticker.wait(1.0):
                    self._record_memory(job)

            ticker = threading.Thread(target=_memory_ticker, daemon=True)
            ticker.start()

            try:
                summary = target_fn(job)
                self._record_memory(job)
                with self._lock:
                    job.summary = summary
                    job.status = "completed"
                    job.finished_at = time.time()
                    if job.total > 0:
                        job.progress = job.total
                self._log(job, f"Completed stage '{stage}': {summary}")
            except Exception as exc:
                self._record_memory(job)
                with self._lock:
                    job.status = "failed"
                    job.error = f"{type(exc).__name__}: {exc}"
                    job.finished_at = time.time()
                self._log(job, f"FAILED: {type(exc).__name__}: {exc}")
            finally:
                stop_ticker.set()

        thread = threading.Thread(target=_worker, daemon=True)
        thread.start()
        return job.to_dict()

    def submit_convert(self, cfg: CompressionConfig) -> dict[str, Any]:
        def _run(job: StudioJob) -> dict[str, Any]:
            def on_layer(idx: int, total: int, metrics: dict[str, Any]) -> None:
                point = {"x": idx + 1, "layer": idx, **metrics, "ts": round(time.time(), 3)}
                self._record_metric(job, point, progress=idx + 1, total=total)
                self._record_memory(job)
                self._log(
                    job,
                    f"Layer {idx + 1}/{total} | rel_err: "
                    f"{metrics.get('mean_rel_err_before_itq', '?')} -> {metrics.get('mean_rel_err_after_itq', '?')}",
                )

            return stream_convert_model(cfg, on_layer_done=on_layer)

        return self.submit("convert", cfg.to_dict(), _run)

    def submit_distill(self, cfg: DistillConfig) -> dict[str, Any]:
        def _run(job: StudioJob) -> dict[str, Any]:
            tokens = load_studio_token_sequences(
                cfg.teacher_model_id,
                cfg.dataset_path,
                num_samples=cfg.num_samples,
                seq_len=cfg.seq_len,
                seed=cfg.seed,
            )

            def on_layer(idx: int, total: int, metrics: dict[str, Any]) -> None:
                point = {"x": idx + 1, "layer": idx, **metrics, "ts": round(time.time(), 3)}
                self._record_metric(job, point, progress=idx + 1, total=total)
                self._record_memory(job)
                self._log(
                    job,
                    f"Block {idx + 1}/{total} | loss: {metrics.get('loss_before', '?')} -> {metrics.get('loss_after', '?')}",
                )

            return run_blockwise_distillation(cfg, token_sequences=tokens, on_layer_done=on_layer)

        return self.submit("distill", cfg.to_dict(), _run)

    def submit_cache_logits(
        self,
        teacher_model_id: str,
        output_dir: str,
        dataset_path: str | None = None,
        top_k: int = 64,
        num_samples: int = 32,
        seq_len: int = 256,
        shard_size: int = 16,
        micro_batch_size: int = 2,
        device: str = "auto",
        dtype: str = "bfloat16",
    ) -> dict[str, Any]:
        params = {
            "teacher_model_id": teacher_model_id,
            "output_dir": output_dir,
            "dataset_path": dataset_path,
            "top_k": top_k,
            "num_samples": num_samples,
            "seq_len": seq_len,
            "shard_size": shard_size,
            "micro_batch_size": micro_batch_size,
            "device": device,
            "dtype": dtype,
        }

        def _run(job: StudioJob) -> dict[str, Any]:
            tokens = load_studio_token_sequences(
                teacher_model_id, dataset_path, num_samples=num_samples, seq_len=seq_len
            )
            self._log(job, f"Streaming teacher '{teacher_model_id}' for top-{top_k} logits...")
            res = extract_teacher_logits_streaming(
                teacher_model_id=teacher_model_id,
                token_sequences=tokens,
                cache_dir=output_dir,
                top_k=top_k,
                shard_size=shard_size,
                micro_batch_size=micro_batch_size,
                device=device,
                dtype=dtype,
            )
            self._record_metric(
                job,
                {"x": 1, "cache_mb": res.get("total_cache_mb", 0), "ts": round(time.time(), 3)},
                progress=1,
                total=1,
            )
            return res

        return self.submit("cache-logits", params, _run)

    def submit_qat(self, cfg: QATConfig) -> dict[str, Any]:
        def _run(job: StudioJob) -> dict[str, Any]:
            def on_step(step: int, stats: dict[str, float]) -> None:
                point = {"x": step, "step": step, **stats, "ts": round(time.time(), 3)}
                self._record_metric(job, point, progress=step, total=cfg.max_steps)
                self._record_memory(job)
                if step == 1 or step == cfg.max_steps or step % max(1, cfg.max_steps // 20) == 0:
                    self._log(
                        job,
                        f"Step {step}/{cfg.max_steps} | loss={stats['loss']:.4f} "
                        f"(kl={stats['kl_loss']:.4f}, ce={stats['ce_loss']:.4f})",
                    )

            return run_offline_qat(cfg, on_step_done=on_step)

        return self.submit("qat", cfg.to_dict(), _run)

    def submit_pack(self, student_dir: str, output_dir: str) -> dict[str, Any]:
        params = {"student_dir": student_dir, "output_dir": output_dir}

        def _run(job: StudioJob) -> dict[str, Any]:
            stats = pack_airbit_checkpoint(student_dir, output_dir)
            self._record_metric(
                job,
                {"x": 1, "total_mb": stats.get("total_mb", 0), "ts": round(time.time(), 3)},
                progress=1,
                total=1,
            )
            return stats

        return self.submit("pack", params, _run)

    def submit_bench(
        self,
        checkpoint_dir: str,
        dataset_path: str | None = None,
        num_samples: int = 8,
        seq_len: int = 128,
        gen_tokens: int = 32,
        device: str = "auto",
        dtype: str = "bfloat16",
        backend: str = "auto",
    ) -> dict[str, Any]:
        params = {
            "checkpoint_dir": checkpoint_dir,
            "dataset_path": dataset_path,
            "num_samples": num_samples,
            "seq_len": seq_len,
            "gen_tokens": gen_tokens,
            "device": device,
            "dtype": dtype,
            "backend": backend,
        }

        def _run(job: StudioJob) -> dict[str, Any]:
            dev = resolve_device(device)
            ckpt = Path(checkpoint_dir).resolve()
            if (ckpt / "airbit_manifest.json").exists():
                model = load_airbit_causal_lm(ckpt, device=dev, dtype=dtype, runtime_backend=backend)
            else:
                dt = resolve_dtype(dtype, dev)
                model = AutoModelForCausalLM.from_pretrained(str(ckpt), torch_dtype=dt).to(dev)
            tokens = load_studio_token_sequences(str(ckpt), dataset_path, num_samples=num_samples, seq_len=seq_len)
            res = evaluate_causal_lm(model, tokens, device=dev, gen_tokens=gen_tokens)
            out = asdict(res)
            out["backend"] = backend
            self._record_metric(
                job,
                {
                    "x": 1,
                    "perplexity": out["perplexity"],
                    "decode_tok_per_sec": out["decode_tok_per_sec"],
                    "ts": round(time.time(), 3),
                },
                progress=1,
                total=1,
            )
            evict_memory(model)
            return out

        return self.submit("bench", params, _run)


class ChatModelCache:
    """Bounded LRU cache (max 2 loaded models) for interactive side-by-side chat comparison."""

    def __init__(self, max_models: int = 2) -> None:
        self._lock = threading.Lock()
        self._max_models = max_models
        self._entries: dict[tuple[str, str, str, str], dict[str, Any]] = {}
        self._lru_order: list[tuple[str, str, str, str]] = []

    def _evict_oldest_if_needed(self) -> None:
        while len(self._lru_order) >= self._max_models:
            old_key = self._lru_order.pop(0)
            entry = self._entries.pop(old_key, None)
            if entry is not None:
                evict_memory(entry.get("model"), entry.get("tokenizer"))

    def unload_all(self) -> int:
        with self._lock:
            count = len(self._entries)
            for entry in self._entries.values():
                evict_memory(entry.get("model"), entry.get("tokenizer"))
            self._entries.clear()
            self._lru_order.clear()
            return count

    def get_or_load(
        self,
        checkpoint: str,
        device: str = "auto",
        dtype: str = "bfloat16",
        backend: str = "auto",
    ) -> dict[str, Any]:
        ckpt_path = Path(checkpoint)
        resolved = str(ckpt_path.resolve()) if ckpt_path.exists() else checkpoint
        key = (resolved, device, dtype, backend)

        with self._lock:
            if key in self._entries:
                self._lru_order.remove(key)
                self._lru_order.append(key)
                return self._entries[key]

            self._evict_oldest_if_needed()
            dev = resolve_device(device)
            dt = resolve_dtype(dtype, dev)

            is_airbit = ckpt_path.exists() and (ckpt_path / "airbit_manifest.json").exists()
            if is_airbit:
                manifest = json.loads((ckpt_path / "airbit_manifest.json").read_text(encoding="utf-8"))
                mode = f"airbit-{manifest.get('mode', 'qat')}"
                model = load_airbit_causal_lm(ckpt_path, device=dev, dtype=dt, runtime_backend=backend)
                set_model_runtime_backend(model, backend)
            else:
                mode = "hf-dense"
                model = AutoModelForCausalLM.from_pretrained(resolved, torch_dtype=dt).to(dev)
            model.eval()

            tokenizer = None
            try:
                tokenizer = AutoTokenizer.from_pretrained(resolved)
            except Exception:
                tokenizer = None

            entry = {
                "model": model,
                "tokenizer": tokenizer,
                "device": dev,
                "mode": mode,
                "backend": backend if is_airbit else "torch",
                "weight_mb": round(measure_model_footprint_mb(model), 3),
                "checkpoint": resolved,
            }
            self._entries[key] = entry
            self._lru_order.append(key)
            return entry

    @torch.no_grad()
    def generate_reply(
        self,
        checkpoint: str,
        prompt: str,
        max_new_tokens: int = 64,
        temperature: float = 0.7,
        top_p: float = 0.9,
        device: str = "auto",
        dtype: str = "bfloat16",
        backend: str = "auto",
    ) -> dict[str, Any]:
        entry = self.get_or_load(checkpoint, device=device, dtype=dtype, backend=backend)
        model = entry["model"]
        tokenizer = entry["tokenizer"]
        dev = entry["device"]

        if tokenizer is not None:
            inputs = tokenizer(prompt, return_tensors="pt").to(dev)
            prompt_len = int(inputs["input_ids"].shape[1])
        else:
            # Graceful synthetic byte-token fallback for tokenizer-less synthetic test checkpoints
            vocab_size = int(getattr(getattr(model.config, "text_config", model.config), "vocab_size", 256))
            raw_ids = [max(1, ord(ch) % max(2, vocab_size - 1)) for ch in (prompt or "hi")[:64]]
            inputs = {"input_ids": torch.tensor([raw_ids], dtype=torch.long, device=dev)}
            prompt_len = len(raw_ids)

        do_sample = temperature > 0.0
        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": max_new_tokens,
            "do_sample": do_sample,
            "use_cache": True,
        }
        if do_sample:
            gen_kwargs["temperature"] = temperature
            gen_kwargs["top_p"] = top_p

        if dev.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        out_ids = model.generate(**inputs, **gen_kwargs)
        if dev.type == "cuda":
            torch.cuda.synchronize()
        elapsed = max(1e-6, time.perf_counter() - t0)

        new_ids = out_ids[0][prompt_len:]
        num_generated = int(new_ids.numel())
        if tokenizer is not None:
            reply = tokenizer.decode(new_ids, skip_special_tokens=True)
        else:
            reply = f"[no tokenizer] generated token ids: {new_ids.tolist()[:24]}"

        return {
            "checkpoint": entry["checkpoint"],
            "mode": entry["mode"],
            "backend": entry["backend"],
            "weight_mb": entry["weight_mb"],
            "reply": reply,
            "tokens_generated": num_generated,
            "latency_ms": round(elapsed * 1000.0, 2),
            "tok_per_sec": round(num_generated / elapsed, 2),
        }
