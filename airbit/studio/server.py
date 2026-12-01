"""FastAPI backend for AirBit Local Web Studio (Phase 5)."""

from __future__ import annotations

import asyncio
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import HTMLResponse, StreamingResponse
from pydantic import BaseModel, Field

from airbit import __version__
from airbit.core.config import CompressionConfig, DistillConfig, QATConfig
from airbit.core.hardware import detect_hardware, estimate_job_budget
from airbit.io.streamer import SafetensorsLayerStreamer
from airbit.runtime import (
    benchmark_cpu_kernel,
    get_runtime_status,
    set_default_backend,
)
from airbit.studio.jobs import ChatModelCache, JobManager, sample_memory_telemetry

_STATIC_DIR = Path(__file__).resolve().parent / "static"


class InspectRequest(BaseModel):
    model_id: str
    bpw: float = Field(default=0.5, gt=0.05, le=4.0)


class BackendRequest(BaseModel):
    backend: str


class KernelBenchRequest(BaseModel):
    in_features: int = Field(default=2048, ge=16, le=32768)
    out_features: int = Field(default=2048, ge=16, le=32768)
    rank: int = Field(default=512, ge=8, le=8192)
    batch_tokens: int = Field(default=1, ge=1, le=256)
    iters: int = Field(default=20, ge=1, le=200)


class ConvertJobRequest(BaseModel):
    model_id: str
    output_dir: str
    target_bpw: float = Field(default=0.5, gt=0.05, le=4.0)
    use_itq: bool = True
    itq_iters: int = Field(default=50, ge=0, le=500)
    svid_iters: int = Field(default=3, ge=1, le=50)
    align_rank_to: int = Field(default=32, ge=1, le=256)
    min_rank: int = Field(default=32, ge=1, le=1024)
    device: str = "auto"
    storage_dtype: str = "bfloat16"
    sensitive_layer_bpw_boost: float = Field(default=0.0, ge=0.0, le=2.0)


class DistillJobRequest(BaseModel):
    teacher_model_id: str
    student_dir: str
    output_dir: str
    dataset_path: str | None = None
    num_samples: int = Field(default=64, ge=1, le=10000)
    seq_len: int = Field(default=256, ge=8, le=8192)
    batch_size: int = Field(default=2, ge=1, le=128)
    epochs_per_block: int = Field(default=2, ge=1, le=50)
    lr: float = Field(default=2e-3, gt=0.0)
    device: str = "auto"
    dtype: str = "bfloat16"


class CacheLogitsJobRequest(BaseModel):
    teacher_model_id: str
    output_dir: str
    dataset_path: str | None = None
    top_k: int = Field(default=64, ge=1, le=1024)
    num_samples: int = Field(default=64, ge=1, le=10000)
    seq_len: int = Field(default=256, ge=8, le=8192)
    shard_size: int = Field(default=16, ge=1, le=512)
    micro_batch_size: int = Field(default=2, ge=1, le=64)
    device: str = "auto"
    dtype: str = "bfloat16"


class QATJobRequest(BaseModel):
    student_dir: str
    logit_cache_dir: str
    output_dir: str
    max_steps: int = Field(default=100, ge=1, le=100000)
    lr: float = Field(default=5e-4, gt=0.0)
    batch_size: int = Field(default=1, ge=1, le=64)
    grad_accum_steps: int = Field(default=4, ge=1, le=256)
    chunk_size: int = Field(default=128, ge=8, le=4096)
    gradient_checkpointing: bool = True
    use_8bit_adam: bool = False
    cpu_offload_optimizer: bool = False
    device: str = "auto"
    dtype: str = "bfloat16"


class PackJobRequest(BaseModel):
    student_dir: str
    output_dir: str


class BenchJobRequest(BaseModel):
    checkpoint_dir: str
    dataset_path: str | None = None
    num_samples: int = Field(default=8, ge=1, le=1000)
    seq_len: int = Field(default=128, ge=8, le=4096)
    gen_tokens: int = Field(default=32, ge=1, le=1024)
    device: str = "auto"
    dtype: str = "bfloat16"
    backend: str = "auto"


class ChatCompareRequest(BaseModel):
    prompt: str = Field(..., min_length=1)
    model_a: str
    model_b: str | None = None
    max_new_tokens: int = Field(default=64, ge=1, le=1024)
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    top_p: float = Field(default=0.9, gt=0.0, le=1.0)
    device: str = "auto"
    dtype: str = "bfloat16"
    backend_a: str = "auto"
    backend_b: str = "auto"


def _discover_checkpoints(root: Path, max_depth: int = 4) -> list[dict[str, Any]]:
    found: list[dict[str, Any]] = []
    if not root.exists() or not root.is_dir():
        return found

    def _walk(cur: Path, depth: int) -> None:
        if depth > max_depth:
            return
        manifest_file = cur / "airbit_manifest.json"
        if manifest_file.exists():
            try:
                manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
                found.append(
                    {
                        "path": str(cur.resolve()),
                        "name": cur.name,
                        "kind": f"airbit-{manifest.get('mode', 'qat')}",
                        "family": manifest.get("family", "unknown"),
                        "target_bpw": manifest.get("target_bpw"),
                        "num_layers": manifest.get("num_layers"),
                        "packed_stats": manifest.get("packed_stats"),
                    }
                )
            except Exception:
                pass
            return

        if (cur / "config.json").exists() and (
            (cur / "model.safetensors").exists() or (cur / "model.safetensors.index.json").exists()
        ):
            found.append(
                {
                    "path": str(cur.resolve()),
                    "name": cur.name,
                    "kind": "hf-teacher",
                    "family": "safetensors",
                }
            )
            return

        try:
            for child in sorted(cur.iterdir()):
                if child.is_dir() and not child.name.startswith(".") and child.name != "__pycache__":
                    _walk(child, depth + 1)
        except OSError:
            pass

    _walk(root, 0)
    return found


def create_studio_app(workdir: str | Path = ".") -> FastAPI:
    """Create and wire the FastAPI application for AirBit Local Web Studio."""
    base_dir = Path(workdir).resolve()
    jobs = JobManager()
    chat_cache = ChatModelCache(max_models=2)

    app = FastAPI(
        title="AirBit Studio",
        description="Local Web Studio for AirBit sub-1-bit LLM compression, distillation & chat comparison.",
        version=__version__,
    )
    app.state.workdir = base_dir
    app.state.jobs = jobs
    app.state.chat_cache = chat_cache

    @app.get("/", response_class=HTMLResponse)
    def index() -> HTMLResponse:
        html_path = _STATIC_DIR / "index.html"
        if not html_path.exists():
            raise HTTPException(status_code=500, detail="Studio UI index.html not found.")
        return HTMLResponse(html_path.read_text(encoding="utf-8"))

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        return {"status": "ok", "version": __version__, "workdir": str(base_dir)}

    @app.get("/api/system")
    def system_info() -> dict[str, Any]:
        hw = detect_hardware(base_dir)
        return {
            "version": __version__,
            "workdir": str(base_dir),
            "hardware": asdict(hw),
            "memory": sample_memory_telemetry(),
            "runtime": get_runtime_status(auto_build_cpu=False),
        }

    @app.get("/api/runtime")
    def runtime_info() -> dict[str, Any]:
        return get_runtime_status(auto_build_cpu=False)

    @app.post("/api/runtime/backend")
    def update_backend(req: BackendRequest) -> dict[str, Any]:
        try:
            chosen = set_default_backend(req.backend)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"default_backend": chosen, "runtime": get_runtime_status(auto_build_cpu=False)}

    @app.post("/api/runtime/bench-kernel")
    def run_kernel_benchmark(req: KernelBenchRequest) -> dict[str, Any]:
        return benchmark_cpu_kernel(
            in_features=req.in_features,
            out_features=req.out_features,
            rank=req.rank,
            batch_tokens=req.batch_tokens,
            iters=req.iters,
            warmup=3,
        )

    @app.post("/api/inspect")
    def inspect_model(req: InspectRequest) -> dict[str, Any]:
        try:
            hw = detect_hardware(base_dir)
            streamer = SafetensorsLayerStreamer(req.model_id)
            params = streamer.estimate_total_params()
            params_b = params / 1e9
            budget = estimate_job_budget(
                hw=hw,
                params_billions=params_b,
                num_layers=streamer.adapter.num_layers,
                target_bpw=req.bpw,
            )
            return {
                "model_id": req.model_id,
                "family": streamer.adapter.family_name,
                "base_prefix": streamer.adapter.base_prefix,
                "num_layers": streamer.adapter.num_layers,
                "total_params": params,
                "budget": asdict(budget),
            }
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"{type(exc).__name__}: {exc}") from exc

    @app.get("/api/checkpoints")
    def list_checkpoints(root: str | None = Query(default=None)) -> dict[str, Any]:
        scan_root = Path(root).resolve() if root else base_dir
        return {"root": str(scan_root), "checkpoints": _discover_checkpoints(scan_root)}

    @app.get("/api/jobs")
    def list_jobs() -> dict[str, Any]:
        return {"jobs": jobs.list_jobs()}

    @app.get("/api/jobs/{job_id}")
    def get_job(job_id: str) -> dict[str, Any]:
        job = jobs.get_job(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail=f"Job not found: {job_id}")
        return job

    @app.get("/api/jobs/{job_id}/events")
    async def job_events(job_id: str) -> StreamingResponse:
        if jobs.get_job(job_id) is None:
            raise HTTPException(status_code=404, detail=f"Job not found: {job_id}")

        async def _stream():
            while True:
                snap = jobs.get_job(job_id)
                if snap is None:
                    break
                payload = json.dumps(snap)
                yield f"data: {payload}\n\n"
                if snap["status"] in ("completed", "failed"):
                    break
                await asyncio.sleep(0.5)

        return StreamingResponse(_stream(), media_type="text/event-stream")

    @app.post("/api/jobs/convert")
    def start_convert(req: ConvertJobRequest) -> dict[str, Any]:
        cfg = CompressionConfig(
            model_id=req.model_id,
            output_dir=req.output_dir,
            target_bpw=req.target_bpw,
            use_itq=req.use_itq,
            itq_iters=req.itq_iters,
            svid_iters=req.svid_iters,
            align_rank_to=req.align_rank_to,
            min_rank=req.min_rank,
            device=req.device,
            storage_dtype=req.storage_dtype,
            sensitive_layer_bpw_boost=req.sensitive_layer_bpw_boost,
        )
        return jobs.submit_convert(cfg)

    @app.post("/api/jobs/distill")
    def start_distill(req: DistillJobRequest) -> dict[str, Any]:
        cfg = DistillConfig(
            teacher_model_id=req.teacher_model_id,
            student_dir=req.student_dir,
            output_dir=req.output_dir,
            dataset_path=req.dataset_path,
            num_samples=req.num_samples,
            seq_len=req.seq_len,
            batch_size=req.batch_size,
            epochs_per_block=req.epochs_per_block,
            lr=req.lr,
            device=req.device,
            dtype=req.dtype,
        )
        return jobs.submit_distill(cfg)

    @app.post("/api/jobs/cache-logits")
    def start_cache_logits(req: CacheLogitsJobRequest) -> dict[str, Any]:
        return jobs.submit_cache_logits(
            teacher_model_id=req.teacher_model_id,
            output_dir=req.output_dir,
            dataset_path=req.dataset_path,
            top_k=req.top_k,
            num_samples=req.num_samples,
            seq_len=req.seq_len,
            shard_size=req.shard_size,
            micro_batch_size=req.micro_batch_size,
            device=req.device,
            dtype=req.dtype,
        )

    @app.post("/api/jobs/qat")
    def start_qat(req: QATJobRequest) -> dict[str, Any]:
        cfg = QATConfig(
            student_dir=req.student_dir,
            logit_cache_dir=req.logit_cache_dir,
            output_dir=req.output_dir,
            max_steps=req.max_steps,
            lr=req.lr,
            batch_size=req.batch_size,
            grad_accum_steps=req.grad_accum_steps,
            chunk_size=req.chunk_size,
            gradient_checkpointing=req.gradient_checkpointing,
            use_8bit_adam=req.use_8bit_adam,
            cpu_offload_optimizer=req.cpu_offload_optimizer,
            device=req.device,
            dtype=req.dtype,
        )
        return jobs.submit_qat(cfg)

    @app.post("/api/jobs/pack")
    def start_pack(req: PackJobRequest) -> dict[str, Any]:
        return jobs.submit_pack(student_dir=req.student_dir, output_dir=req.output_dir)

    @app.post("/api/jobs/bench")
    def start_bench(req: BenchJobRequest) -> dict[str, Any]:
        return jobs.submit_bench(
            checkpoint_dir=req.checkpoint_dir,
            dataset_path=req.dataset_path,
            num_samples=req.num_samples,
            seq_len=req.seq_len,
            gen_tokens=req.gen_tokens,
            device=req.device,
            dtype=req.dtype,
            backend=req.backend,
        )

    @app.post("/api/chat/compare")
    def chat_compare(req: ChatCompareRequest) -> dict[str, Any]:
        try:
            res_a = chat_cache.generate_reply(
                checkpoint=req.model_a,
                prompt=req.prompt,
                max_new_tokens=req.max_new_tokens,
                temperature=req.temperature,
                top_p=req.top_p,
                device=req.device,
                dtype=req.dtype,
                backend=req.backend_a,
            )
            res_b = None
            if req.model_b and req.model_b.strip():
                res_b = chat_cache.generate_reply(
                    checkpoint=req.model_b.strip(),
                    prompt=req.prompt,
                    max_new_tokens=req.max_new_tokens,
                    temperature=req.temperature,
                    top_p=req.top_p,
                    device=req.device,
                    dtype=req.dtype,
                    backend=req.backend_b,
                )
            return {
                "prompt": req.prompt,
                "model_a": res_a,
                "model_b": res_b,
                "memory": sample_memory_telemetry(),
            }
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"{type(exc).__name__}: {exc}") from exc

    @app.post("/api/chat/unload")
    def chat_unload() -> dict[str, Any]:
        evicted = chat_cache.unload_all()
        return {"evicted_models": evicted, "memory": sample_memory_telemetry()}

    return app
