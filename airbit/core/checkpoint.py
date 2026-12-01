"""Crash-safe atomic checkpoint and resume state for long streaming jobs."""

from __future__ import annotations

import json
import os
import tempfile
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class StageStatus:
    name: str
    status: str = "pending"  # pending | running | completed | failed
    completed_items: list[str] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)
    updated_at: float = field(default_factory=time.time)


@dataclass
class JobState:
    job_id: str
    model_id: str
    output_dir: str
    config: dict[str, Any] = field(default_factory=dict)
    stages: dict[str, StageStatus] = field(default_factory=dict)
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)

    @property
    def state_path(self) -> Path:
        return Path(self.output_dir) / "airbit_job_state.json"

    def ensure_stage(self, name: str) -> StageStatus:
        if name not in self.stages:
            self.stages[name] = StageStatus(name=name)
        return self.stages[name]

    def mark_item_done(self, stage_name: str, item_id: str, metrics: dict[str, Any] | None = None) -> None:
        stage = self.ensure_stage(stage_name)
        stage.status = "running"
        if item_id not in stage.completed_items:
            stage.completed_items.append(item_id)
        if metrics:
            stage.metrics[item_id] = metrics
        stage.updated_at = time.time()
        self.updated_at = stage.updated_at
        self.save()

    def is_item_done(self, stage_name: str, item_id: str) -> bool:
        stage = self.stages.get(stage_name)
        return bool(stage and item_id in stage.completed_items)

    def mark_stage_completed(self, stage_name: str, summary: dict[str, Any] | None = None) -> None:
        stage = self.ensure_stage(stage_name)
        stage.status = "completed"
        if summary:
            stage.metrics["_summary"] = summary
        stage.updated_at = time.time()
        self.updated_at = stage.updated_at
        self.save()

    def save(self) -> None:
        out_dir = Path(self.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        payload = {
            "job_id": self.job_id,
            "model_id": self.model_id,
            "output_dir": self.output_dir,
            "config": self.config,
            "stages": {k: asdict(v) for k, v in self.stages.items()},
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }
        # Atomic write via temp file + rename
        fd, tmp_name = tempfile.mkstemp(dir=out_dir, prefix=".state_", suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(payload, f, indent=2)
            os.replace(tmp_name, self.state_path)
        except Exception:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)
            raise

    @classmethod
    def load_or_create(
        cls,
        output_dir: str | Path,
        model_id: str,
        config: dict[str, Any] | None = None,
    ) -> "JobState":
        out_path = Path(output_dir)
        state_file = out_path / "airbit_job_state.json"
        if state_file.exists():
            data = json.loads(state_file.read_text(encoding="utf-8"))
            stages = {k: StageStatus(**v) for k, v in data.get("stages", {}).items()}
            return cls(
                job_id=data["job_id"],
                model_id=data["model_id"],
                output_dir=str(out_path),
                config=data.get("config", {}),
                stages=stages,
                created_at=data.get("created_at", time.time()),
                updated_at=data.get("updated_at", time.time()),
            )
        state = cls(
            job_id=f"airbit_{int(time.time())}",
            model_id=model_id,
            output_dir=str(out_path),
            config=config or {},
        )
        state.save()
        return state
