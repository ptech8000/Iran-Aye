"""Business logic: demo scene seeding, cloud GPU dispatch, and local preview simulation."""

from __future__ import annotations

import asyncio
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
from sqlalchemy import select
from sqlalchemy.orm import Session

from .config import ROOT_DIR, settings
from .db import SessionLocal
from .events import event_broker
from .models import Calibration, Measurement, ScanJob, SceneAsset, StageRun

# Ensure services/pipeline is importable even before editable install
PIPELINE_PKG_DIR = ROOT_DIR / "services" / "pipeline"
if str(PIPELINE_PKG_DIR) not in sys.path:
    sys.path.insert(0, str(PIPELINE_PKG_DIR))

from iran_aye_pipeline.demo_generator import generate_demo_room  # noqa: E402

DEMO_SCAN_ID = "demo-studio-living-room"


def ensure_demo_scene_seeded(db: Session) -> ScanJob:
    """Create the deterministic Studio Living Room (Demo) scan & assets if absent."""
    existing = db.get(ScanJob, DEMO_SCAN_ID)
    demo_dir = settings.storage_dir / "scans" / DEMO_SCAN_ID
    required_files = [
        demo_dir / "collision.glb",
        demo_dir / "scene.spz",
        demo_dir / "floorplan.svg",
        demo_dir / "floorplan.json",
    ]
    if existing and all(p.exists() for p in required_files):
        return existing

    res = generate_demo_room(demo_dir, title="Studio Living Room (Demo)", num_gaussians=28_000)
    assert res.export is not None
    fp = res.export.floorplan

    if existing is None:
        job = ScanJob(
            id=DEMO_SCAN_ID,
            title="Studio Living Room (Demo)",
            status="ready",
            progress_pct=100,
            profile="production",
            video_object_key=f"scans/{DEMO_SCAN_ID}/demo_walkthrough.mp4",
            video_metadata={"fps": 30.0, "resolution": [1920, 1080], "duration_sec": 58.0, "source": "demo"},
            completed_at=datetime.now(timezone.utc),
        )
        db.add(job)
        db.flush()

        for st in res.stages:
            db.add(
                StageRun(
                    scan_job_id=job.id,
                    stage_name=st.stage_name,
                    duration_sec=st.duration_sec,
                    vram_peak_gb=st.vram_peak_gb,
                    metrics=st.metrics,
                )
            )

        asset = SceneAsset(
            scan_job_id=job.id,
            splat_url=f"/storage/scans/{DEMO_SCAN_ID}/scene.spz",
            splat_ply_url=f"/storage/scans/{DEMO_SCAN_ID}/scene.ply",
            mesh_url=f"/storage/scans/{DEMO_SCAN_ID}/collision.glb",
            floorplan_url=f"/storage/scans/{DEMO_SCAN_ID}/floorplan.svg",
            floorplan_json_url=f"/storage/scans/{DEMO_SCAN_ID}/floorplan.json",
            bounds_min_max={"min": fp.bounds_min, "max": fp.bounds_max},
            estimated_floor_area_sqm=fp.floor_area_sqm,
        )
        db.add(asset)
        db.flush()

        db.add(
            Calibration(
                scene_asset_id=asset.id,
                method="synthetic_metric",
                scale_multiplier=1.0,
                reference_points=[[0.0, 0.0, 2.10], [0.0, 2.10, 2.10]],
                reference_distance_m=2.10,
            )
        )

        # Pre-seed two helpful architectural measurements so users see live 3D labels right away
        db.add(
            Measurement(
                scene_asset_id=asset.id,
                type="distance",
                label="Room Width (West → East Wall)",
                points_3d=[[-2.70, 1.25, -2.05], [2.70, 1.25, -2.05]],
                value_metric=5.40,
            )
        )
        db.add(
            Measurement(
                scene_asset_id=asset.id,
                type="distance",
                label="Doorway Reference Height",
                points_3d=[[0.45, 0.0, 2.10], [0.45, 2.10, 2.10]],
                value_metric=2.10,
            )
        )
        db.commit()
        db.refresh(job)
        return job

    return existing


async def dispatch_or_simulate_scan(scan_id: str, video_rel_key: str, profile: str) -> None:
    """Dispatch scan job to Cloud GPU webhook (Modal/RunPod) if configured,
    otherwise run a fast CPU demo-preview pipeline so the upload→SSE→3D flow works locally."""
    if settings.gpu_webhook_url:
        video_url = f"{settings.api_callback_base_url}/storage/{video_rel_key}"
        callback_url = f"{settings.api_callback_base_url}/api/scans/{scan_id}/stage-update"
        payload = {
            "scan_id": scan_id,
            "video_url": video_url,
            "callback_url": callback_url,
            "profile": profile,
            "api_token": settings.gpu_api_token or None,
        }
        try:
            async with httpx.AsyncClient(timeout=30.0) as client:
                resp = await client.post(settings.gpu_webhook_url, json=payload)
                resp.raise_for_status()
            await event_broker.publish(
                scan_id,
                {"scan_id": scan_id, "stage": "dispatch", "status": "extracting", "progress_pct": 5},
            )
            return
        except Exception as exc:
            with SessionLocal() as db:
                job = db.get(ScanJob, scan_id)
                if job:
                    job.status = "failed"
                    db.add(
                        StageRun(
                            scan_job_id=scan_id,
                            stage_name="cloud_dispatch",
                            error_log=f"Cloud GPU webhook failed: {exc}",
                        )
                    )
                    db.commit()
            await event_broker.publish(
                scan_id,
                {"scan_id": scan_id, "stage": "cloud_dispatch", "status": "failed", "progress_pct": 0, "error": str(exc)},
            )
            return

    # Local CPU mode (no GPU webhook configured): walk through all 5 stages and generate preview artifacts
    stages_sim: list[tuple[str, str, int, dict[str, Any]]] = [
        ("01_keyframes", "extracting", 18, {"mode": "local_preview", "selected_keyframes": 120}),
        ("02_sfm", "sfm", 38, {"mode": "local_preview", "backend": "hloc_superpoint_lightglue"}),
        ("03_metric_align", "aligning", 56, {"mode": "local_preview", "scale_method": "unidepth_v2"}),
        ("04_train_splat", "training", 78, {"mode": "local_preview", "representation": "2dgs", "psnr_db": 29.8}),
        ("05_export", "exporting", 92, {"mode": "local_preview", "format": "spz+glb+svg"}),
    ]
    for stage_name, status_label, pct, metrics in stages_sim:
        await asyncio.sleep(0.55)
        with SessionLocal() as db:
            job = db.get(ScanJob, scan_id)
            if not job:
                return
            job.status = status_label
            job.progress_pct = pct
            db.add(StageRun(scan_job_id=scan_id, stage_name=stage_name, duration_sec=0.55, metrics=metrics))
            db.commit()
        await event_broker.publish(
            scan_id,
            {"scan_id": scan_id, "stage": stage_name, "status": status_label, "progress_pct": pct, "metrics": metrics},
        )

    out_dir = settings.storage_dir / "scans" / scan_id
    res = await asyncio.to_thread(generate_demo_room, out_dir, f"Scan {scan_id[:8]}", 22_000)
    assert res.export is not None
    fp = res.export.floorplan

    with SessionLocal() as db:
        job = db.get(ScanJob, scan_id)
        if not job:
            return
        job.status = "ready"
        job.progress_pct = 100
        job.completed_at = datetime.now(timezone.utc)

        asset = db.scalar(select(SceneAsset).where(SceneAsset.scan_job_id == scan_id))
        if asset is None:
            asset = SceneAsset(scan_job_id=scan_id)
            db.add(asset)
        asset.splat_url = f"/storage/scans/{scan_id}/scene.spz"
        asset.splat_ply_url = f"/storage/scans/{scan_id}/scene.ply"
        asset.mesh_url = f"/storage/scans/{scan_id}/collision.glb"
        asset.floorplan_url = f"/storage/scans/{scan_id}/floorplan.svg"
        asset.floorplan_json_url = f"/storage/scans/{scan_id}/floorplan.json"
        asset.bounds_min_max = {"min": fp.bounds_min, "max": fp.bounds_max}
        asset.estimated_floor_area_sqm = fp.floor_area_sqm
        db.flush()

        if asset.calibration is None:
            db.add(Calibration(scene_asset_id=asset.id, method="unidepth", scale_multiplier=1.0))
        db.commit()

    await event_broker.publish(
        scan_id,
        {"scan_id": scan_id, "stage": "complete", "status": "ready", "progress_pct": 100},
    )


def load_floorplan_json(scan_id: str) -> dict[str, Any] | None:
    path = settings.storage_dir / "scans" / scan_id / "floorplan.json"
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))
