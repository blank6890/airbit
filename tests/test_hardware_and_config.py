"""Tests for BPW-to-rank math, hardware profiling, and atomic JobState checkpoints."""

from pathlib import Path

from airbit.core.checkpoint import JobState
from airbit.core.config import compute_effective_bpw, solve_rank_for_bpw
from airbit.core.hardware import detect_hardware, estimate_job_budget


def test_bpw_rank_solver_realistic_gemma_shapes() -> None:
    # Gemma 2 9B / 27B style linear projection shapes
    for out_f, in_f in [(3584, 3584), (14336, 3584), (4608, 18432)]:
        for target_bpw in (0.25, 0.5, 0.75):
            r = solve_rank_for_bpw(out_f, in_f, target_bpw=target_bpw, align_to=32, min_rank=32)
            assert r % 32 == 0
            eff = compute_effective_bpw(out_f, in_f, r)
            # Effective BPW should be <= target_bpw (within rounding tolerance)
            assert eff <= target_bpw + 0.02, f"Expected <= {target_bpw}, got {eff} (r={r})"


def test_bpw_rank_solver_small_matrix() -> None:
    r = solve_rank_for_bpw(64, 64, target_bpw=0.5, align_to=32, min_rank=8)
    assert 1 <= r <= 64


def test_hardware_detection_and_budget(tmp_path: Path) -> None:
    hw = detect_hardware(tmp_path)
    assert hw.cpu_cores_logical >= 1
    assert hw.ram_total_gb > 0
    assert hw.disk_free_gb >= 0

    budget = estimate_job_budget(hw, params_billions=27.0, num_layers=46, target_bpw=0.5)
    assert budget.fp16_teacher_gb == 54.0
    assert budget.single_layer_fp16_gb < 1.5
    assert budget.packed_output_gb < 3.0


def test_job_state_atomic_resume(tmp_path: Path) -> None:
    job = JobState.load_or_create(tmp_path, model_id="google/gemma-2-2b-it", config={"bpw": 0.5})
    assert not job.is_item_done("convert", "layer_0000")

    job.mark_item_done("convert", "layer_0000", metrics={"rel_err": 0.12})
    job.mark_stage_completed("convert", summary={"layers": 1})

    reloaded = JobState.load_or_create(tmp_path, model_id="google/gemma-2-2b-it")
    assert reloaded.is_item_done("convert", "layer_0000")
    assert reloaded.stages["convert"].status == "completed"
    assert reloaded.stages["convert"].metrics["layer_0000"]["rel_err"] == 0.12
