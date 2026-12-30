"""Celery GPU worker consumer for Docker/RunPod/local NVIDIA deployments."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import httpx

try:
    from celery import Celery
except ImportError:  # pragma: no cover
    Celery = None  # type: ignore[assignment]

REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379/0")
API_CALLBACK_BASE = os.getenv("API_CALLBACK_BASE_URL", "http://localhost:8000")
STORAGE_DIR = Path(os.getenv("LOCAL_STORAGE_DIR", "./storage"))

celery_app = Celery("iran_aye_worker", broker=REDIS_URL, backend=REDIS_URL) if Celery else None


def _execute_scan(scan_id: str, video_path: str, output_dir: str, profile: str = "fast") -> dict[str, Any]:
    from .config import PipelineConfig
    from .runner import run_pipeline

    callback_url = f"{API_CALLBACK_BASE.rstrip('/')}/api/scans/{scan_id}/stage-update"

    def _callback(stage: str, status: str, pct: int, metrics: dict[str, Any] | None = None) -> None:
        try:
            httpx.post(
                callback_url,
                json={"stage": stage, "status": status, "progress_pct": pct, "metrics": metrics or {}},
                timeout=15.0,
            )
        except Exception:
            pass

    cfg = PipelineConfig.from_profile(profile)
    res = run_pipeline(Path(video_path), Path(output_dir), config=cfg, progress_callback=_callback)
    return res.to_dict()


if celery_app is not None:

    @celery_app.task(name="iran_aye.reconstruct_room")
    def reconstruct_room_task(scan_id: str, video_path: str, output_dir: str, profile: str = "fast") -> dict[str, Any]:
        return _execute_scan(scan_id, video_path, output_dir, profile=profile)
