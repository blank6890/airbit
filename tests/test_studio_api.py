"""Integration tests for Phase 5: AirBit Local Web Studio (FastAPI backend + live charts + chat)."""

import time
from pathlib import Path

import torch
from fastapi.testclient import TestClient
from transformers import Gemma2Config, Gemma2ForCausalLM

from airbit.studio import create_studio_app


def _wait_for_job(client: TestClient, job_id: str, timeout_s: float = 30.0) -> dict:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        res = client.get(f"/api/jobs/{job_id}")
        assert res.status_code == 200
        data = res.json()
        if data["status"] in ("completed", "failed"):
            return data
        time.sleep(0.1)
    raise TimeoutError(f"Job {job_id} did not complete within {timeout_s}s")


def test_studio_api_pipeline_sse_and_side_by_side_chat(tmp_path: Path) -> None:
    torch.manual_seed(77)
    teacher_dir = tmp_path / "tiny_gemma2"
    cfg = Gemma2Config(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        sliding_window=32,
        max_position_embeddings=64,
        tie_word_embeddings=True,
    )
    Gemma2ForCausalLM(cfg).save_pretrained(str(teacher_dir), safe_serialization=True)

    app = create_studio_app(workdir=tmp_path)
    client = TestClient(app)

    # 1. Dashboard UI HTML & health/system/runtime endpoints
    r_index = client.get("/")
    assert r_index.status_code == 200
    assert "AirBit Studio" in r_index.text

    assert client.get("/api/health").json()["status"] == "ok"

    sys_info = client.get("/api/system").json()
    assert "hardware" in sys_info and "memory" in sys_info and "runtime" in sys_info
    assert sys_info["memory"]["process_rss_mb"] > 0

    r_bad = client.post("/api/runtime/backend", json={"backend": "invalid_xyz"})
    assert r_bad.status_code == 400
    r_ok = client.post("/api/runtime/backend", json={"backend": "auto"})
    assert r_ok.status_code == 200
    assert r_ok.json()["default_backend"] == "auto"

    # 2. Micro-benchmark endpoint
    kb = client.post(
        "/api/runtime/bench-kernel",
        json={"in_features": 128, "out_features": 128, "rank": 32, "batch_tokens": 1, "iters": 3},
    )
    assert kb.status_code == 200
    assert kb.json()["torch_ms"] > 0

    # 3. Inspect endpoint + checkpoint discovery
    insp = client.post("/api/inspect", json={"model_id": str(teacher_dir), "bpw": 0.5})
    assert insp.status_code == 200
    assert insp.json()["family"] == "gemma2"
    assert insp.json()["budget"]["stage4_qat_cpu_offload_gpu_mem_gb"] > 0

    ckpts = client.get("/api/checkpoints").json()["checkpoints"]
    assert any(c["name"] == "tiny_gemma2" and c["kind"] == "hf-teacher" for c in ckpts)

    # 4. Run Stage 1-2 Convert job & verify live metrics + memory telemetry + SSE stream
    stage2_dir = tmp_path / "stage2_out"
    r_conv = client.post(
        "/api/jobs/convert",
        json={
            "model_id": str(teacher_dir),
            "output_dir": str(stage2_dir),
            "target_bpw": 0.6,
            "use_itq": True,
            "itq_iters": 10,
            "svid_iters": 2,
            "align_rank_to": 16,
            "min_rank": 16,
            "device": "cpu",
            "storage_dtype": "float32",
        },
    )
    assert r_conv.status_code == 200
    conv_id = r_conv.json()["job_id"]
    conv_done = _wait_for_job(client, conv_id)
    assert conv_done["status"] == "completed", conv_done.get("error")
    assert len(conv_done["metrics_history"]) == 2
    assert len(conv_done["memory_history"]) >= 2
    assert conv_done["summary"]["layers_converted"] == 2

    # Verify SSE endpoint streams valid JSON payload
    with client.stream("GET", f"/api/jobs/{conv_id}/events") as stream:
        assert stream.status_code == 200
        body = "".join(stream.iter_text())
        assert "data: " in body and conv_id in body

    # 5. Run Stage 5 Pack job
    packed_dir = tmp_path / "packed_out"
    r_pack = client.post(
        "/api/jobs/pack",
        json={"student_dir": str(stage2_dir), "output_dir": str(packed_dir)},
    )
    assert r_pack.status_code == 200
    pack_done = _wait_for_job(client, r_pack.json()["job_id"])
    assert pack_done["status"] == "completed", pack_done.get("error")
    assert pack_done["summary"]["packed_layers"] == 2

    # Verify packed checkpoint shows up in workspace discovery
    ckpts_after = client.get("/api/checkpoints").json()["checkpoints"]
    assert any(c["name"] == "packed_out" and c["kind"] == "airbit-packed" for c in ckpts_after)

    # 6. Run Benchmark job
    r_bench = client.post(
        "/api/jobs/bench",
        json={
            "checkpoint_dir": str(packed_dir),
            "num_samples": 2,
            "seq_len": 16,
            "gen_tokens": 4,
            "device": "cpu",
            "dtype": "float32",
            "backend": "cpu",
        },
    )
    assert r_bench.status_code == 200
    bench_done = _wait_for_job(client, r_bench.json()["job_id"])
    assert bench_done["status"] == "completed", bench_done.get("error")
    assert bench_done["summary"]["decode_tok_per_sec"] > 0

    # 7. Side-by-side Chat Comparison (AirBit Packed vs HF FP16 Teacher) + Unload
    r_chat = client.post(
        "/api/chat/compare",
        json={
            "prompt": "Hello AirBit",
            "model_a": str(packed_dir),
            "model_b": str(teacher_dir),
            "max_new_tokens": 6,
            "temperature": 0.0,
            "device": "cpu",
            "dtype": "float32",
            "backend_a": "cpu",
            "backend_b": "torch",
        },
    )
    assert r_chat.status_code == 200, r_chat.text
    chat_data = r_chat.json()
    assert chat_data["model_a"]["mode"] == "airbit-packed"
    assert chat_data["model_a"]["tokens_generated"] > 0
    assert chat_data["model_a"]["tok_per_sec"] > 0
    assert chat_data["model_b"]["mode"] == "hf-dense"
    assert chat_data["model_b"]["tokens_generated"] > 0

    r_unload = client.post("/api/chat/unload")
    assert r_unload.status_code == 200
    assert r_unload.json()["evicted_models"] == 2
