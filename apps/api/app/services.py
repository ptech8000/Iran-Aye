"""Business logic: demo scene seeding, cloud GPU dispatch, and real local CV reconstruction."""

from __future__ import annotations

import asyncio
import json
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from .config import ROOT_DIR, settings
from .db import SessionLocal
from .events import event_broker
from .models import Calibration, Measurement, ScanJob, SceneAsset, StageRun

PIPELINE_PKG_DIR = ROOT_DIR / "services" / "pipeline"
if str(PIPELINE_PKG_DIR) not in sys.path:
    sys.path.insert(0, str(PIPELINE_PKG_DIR))

from iran_aye_pipeline.config import PipelineConfig  # noqa: E402
from iran_aye_pipeline.demo_generator import generate_demo_room  # noqa: E402
from iran_aye_pipeline.runner import run_pipeline  # noqa: E402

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


def persist_pipeline_result(scan_id: str, res_dict: dict[str, Any]) -> None:
    """Persist completed real reconstruction artifacts & stage telemetry to DB."""
    export = res_dict.get("export") or {}
    fp = export.get("floorplan") or {}
    alignment = res_dict.get("alignment") or {}
    stages = res_dict.get("stages") or []

    with SessionLocal() as db:
        job = db.get(ScanJob, scan_id)
        if not job:
            return
        job.status = "ready"
        job.progress_pct = 100
        job.completed_at = datetime.now(timezone.utc)

        # Replace previous stage runs with accurate measured stage telemetry
        db.execute(delete(StageRun).where(StageRun.scan_job_id == scan_id))
        for st in stages:
            db.add(
                StageRun(
                    scan_job_id=scan_id,
                    stage_name=st["stage_name"],
                    duration_sec=float(st.get("duration_sec", 0.0)),
                    vram_peak_gb=float(st.get("vram_peak_gb", 0.0)),
                    metrics=st.get("metrics", {}),
                )
            )

        asset = db.scalar(select(SceneAsset).where(SceneAsset.scan_job_id == scan_id))
        if asset is None:
            asset = SceneAsset(scan_job_id=scan_id)
            db.add(asset)

        asset.splat_url = f"/storage/scans/{scan_id}/scene.spz"
        asset.splat_ply_url = f"/storage/scans/{scan_id}/scene.ply"
        asset.mesh_url = f"/storage/scans/{scan_id}/collision.glb"
        asset.floorplan_url = f"/storage/scans/{scan_id}/floorplan.svg"
        asset.floorplan_json_url = f"/storage/scans/{scan_id}/floorplan.json"
        asset.bounds_min_max = {
            "min": fp.get("bounds_min", []),
            "max": fp.get("bounds_max", []),
        }
        asset.estimated_floor_area_sqm = float(fp.get("floor_area_sqm", 0.0))
        db.flush()

        cal = db.scalar(select(Calibration).where(Calibration.scene_asset_id == asset.id))
        method = alignment.get("scale_method", "camera_height_prior")
        if cal is None:
            db.add(Calibration(scene_asset_id=asset.id, method=method, scale_multiplier=1.0))
        else:
            cal.method = method
            cal.scale_multiplier = 1.0
        db.commit()


async def dispatch_or_run_local_scan(scan_id: str, video_rel_key: str, profile: str) -> None:
    """Dispatch scan job to Cloud GPU webhook (Modal/RunPod) if configured,
    otherwise execute the REAL local OpenCV+SciPy Multi-View Reconstruction pipeline."""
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

    # Real Local CPU Computer Vision Reconstruction (NEVER fakes with demo room!)
    loop = asyncio.get_running_loop()
    video_path = settings.storage_dir / video_rel_key
    out_dir = settings.storage_dir / "scans" / scan_id

    def _progress_cb(stage: str, status_label: str, pct: int, metrics: dict[str, Any] | None = None) -> None:
        with SessionLocal() as db:
            job = db.get(ScanJob, scan_id)
            if job:
                job.status = status_label
                job.progress_pct = pct
                db.commit()
        asyncio.run_coroutine_threadsafe(
            event_broker.publish(
                scan_id,
                {
                    "scan_id": scan_id,
                    "stage": stage,
                    "status": status_label,
                    "progress_pct": pct,
                    "metrics": metrics or {},
                },
            ),
            loop,
        )

    try:
        cfg = PipelineConfig.from_profile(profile)
        res = await asyncio.to_thread(
            run_pipeline,
            video_path=video_path,
            output_dir=out_dir,
            config=cfg,
            progress_callback=_progress_cb,
        )
        persist_pipeline_result(scan_id, res.to_dict())
        await event_broker.publish(
            scan_id,
            {"scan_id": scan_id, "stage": "complete", "status": "ready", "progress_pct": 100},
        )
    except Exception as exc:
        with SessionLocal() as db:
            job = db.get(ScanJob, scan_id)
            if job:
                job.status = "failed"
                db.add(
                    StageRun(
                        scan_job_id=scan_id,
                        stage_name="local_reconstruction",
                        error_log=str(exc),
                    )
                )
                db.commit()
        await event_broker.publish(
            scan_id,
            {"scan_id": scan_id, "stage": "failed", "status": "failed", "progress_pct": 0, "error": str(exc)},
        )


def import_gpu_bundle_zip(scan_id: str, zip_bytes: bytes, db: Session) -> SceneAsset:
    """Import a `.zip` bundle produced by Colab/Modal GPU containing `.spz`, `.glb`, `floorplan.*`."""
    scan_dir = settings.storage_dir / "scans" / scan_id
    scan_dir.mkdir(parents=True, exist_ok=True)
    tmp_zip = scan_dir / "_imported_bundle.zip"
    tmp_zip.write_bytes(zip_bytes)

    wanted = {"scene.spz", "scene.ply", "collision.glb", "floorplan.svg", "floorplan.json", "scene_manifest.json"}
    extracted: set[str] = set()
    with zipfile.ZipFile(tmp_zip, "r") as zf:
        for member in zf.infolist():
            if member.is_dir():
                continue
            base = Path(member.filename).name
            if base in wanted:
                (scan_dir / base).write_bytes(zf.read(member))
                extracted.add(base)
    tmp_zip.unlink(missing_ok=True)

    if not extracted:
        raise ValueError("Zip bundle did not contain any recognized artifacts (scene.spz, collision.glb, floorplan.json).")

    job = db.get(ScanJob, scan_id)
    if job is None:
        raise ValueError("Scan job not found")
    job.status = "ready"
    job.progress_pct = 100
    job.completed_at = datetime.now(timezone.utc)

    asset = db.scalar(select(SceneAsset).where(SceneAsset.scan_job_id == scan_id))
    if asset is None:
        asset = SceneAsset(scan_job_id=scan_id)
        db.add(asset)

    if "scene.spz" in extracted:
        asset.splat_url = f"/storage/scans/{scan_id}/scene.spz"
    if "scene.ply" in extracted:
        asset.splat_ply_url = f"/storage/scans/{scan_id}/scene.ply"
    if "collision.glb" in extracted:
        asset.mesh_url = f"/storage/scans/{scan_id}/collision.glb"
    if "floorplan.svg" in extracted:
        asset.floorplan_url = f"/storage/scans/{scan_id}/floorplan.svg"
    if "floorplan.json" in extracted:
        asset.floorplan_json_url = f"/storage/scans/{scan_id}/floorplan.json"
        fp = load_floorplan_json(scan_id)
        if fp:
            asset.estimated_floor_area_sqm = float(fp.get("floor_area_sqm", 0.0))
            asset.bounds_min_max = {"min": fp.get("bounds_min", []), "max": fp.get("bounds_max", [])}
    db.flush()
    if asset.calibration is None:
        db.add(Calibration(scene_asset_id=asset.id, method="unidepth", scale_multiplier=1.0))
    db.commit()
    db.refresh(asset)
    return asset


def load_floorplan_json(scan_id: str) -> dict[str, Any] | None:
    path = settings.storage_dir / "scans" / scan_id / "floorplan.json"
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))
