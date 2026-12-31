"""FastAPI entrypoint for the Ìran-Àyè control plane."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from sqlalchemy import select
from sqlalchemy.orm import Session, selectinload

from .config import settings
from .db import Base, SessionLocal, engine, get_db
from .events import event_broker
from .models import Calibration, Measurement, ScanJob, SceneAsset, StageRun
from .schemas import (
    CalibrationOut,
    CalibrationUpdateIn,
    MeasurementIn,
    MeasurementOut,
    ScanJobCreateIn,
    ScanJobOut,
    StageUpdateWebhookIn,
)
from .services import (
    dispatch_or_run_local_scan,
    ensure_demo_scene_seeded,
    import_gpu_bundle_zip,
    load_floorplan_json,
)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    Base.metadata.create_all(bind=engine)
    with SessionLocal() as db:
        ensure_demo_scene_seeded(db)
    yield


app = FastAPI(
    title="Ìran-Àyè Spatial Vision API",
    version="0.1.0",
    description="Control plane for monocular 3D Gaussian Splatting, metric mesh raycasting & 2D floorplans",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins + ["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

settings.storage_dir.mkdir(parents=True, exist_ok=True)
app.mount("/storage", StaticFiles(directory=str(settings.storage_dir)), name="storage")


def _load_scan_full(db: Session, scan_id: str) -> ScanJob | None:
    stmt = (
        select(ScanJob)
        .where(ScanJob.id == scan_id)
        .options(
            selectinload(ScanJob.stage_runs),
            selectinload(ScanJob.scene_asset).selectinload(SceneAsset.calibration),
            selectinload(ScanJob.scene_asset).selectinload(SceneAsset.measurements),
        )
    )
    return db.scalar(stmt)


@app.get("/api/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "service": "iran-aye-api",
        "gpu_mode": "cloud_webhook" if settings.gpu_webhook_url else "local_cpu_sfm",
        "gpu_webhook_configured": bool(settings.gpu_webhook_url),
    }


@app.get("/api/scans", response_model=list[ScanJobOut])
def list_scans(db: Session = Depends(get_db)) -> list[ScanJob]:
    stmt = (
        select(ScanJob)
        .options(
            selectinload(ScanJob.stage_runs),
            selectinload(ScanJob.scene_asset).selectinload(SceneAsset.calibration),
            selectinload(ScanJob.scene_asset).selectinload(SceneAsset.measurements),
        )
        .order_by(ScanJob.created_at.desc())
    )
    return list(db.scalars(stmt).all())


@app.post("/api/scans", response_model=ScanJobOut, status_code=201)
def create_scan(payload: ScanJobCreateIn, db: Session = Depends(get_db)) -> ScanJob:
    job = ScanJob(title=payload.title.strip(), profile=payload.profile, status="queued", progress_pct=0)
    db.add(job)
    db.commit()
    loaded = _load_scan_full(db, job.id)
    assert loaded is not None
    return loaded


@app.get("/api/scans/{scan_id}", response_model=ScanJobOut)
def get_scan(scan_id: str, db: Session = Depends(get_db)) -> ScanJob:
    job = _load_scan_full(db, scan_id)
    if not job:
        raise HTTPException(status_code=404, detail="Scan job not found")
    return job


@app.delete("/api/scans/{scan_id}", status_code=204)
def delete_scan(scan_id: str, db: Session = Depends(get_db)) -> None:
    job = db.get(ScanJob, scan_id)
    if not job:
        raise HTTPException(status_code=404, detail="Scan job not found")
    db.delete(job)
    db.commit()


@app.post("/api/scans/{scan_id}/upload", response_model=ScanJobOut)
async def upload_scan_video(
    scan_id: str,
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
) -> ScanJob:
    """Upload handheld phone video (.mp4/.mov) and trigger Cloud GPU or local preview pipeline."""
    job = db.get(ScanJob, scan_id)
    if not job:
        raise HTTPException(status_code=404, detail="Scan job not found")

    ext = Path(file.filename or "video.mp4").suffix.lower() or ".mp4"
    if ext not in {".mp4", ".mov", ".m4v", ".webm", ".mkv"}:
        raise HTTPException(status_code=400, detail=f"Unsupported video extension: {ext}")

    scan_dir = settings.storage_dir / "scans" / scan_id
    scan_dir.mkdir(parents=True, exist_ok=True)
    target_path = scan_dir / f"raw_video{ext}"

    total_bytes = 0
    with open(target_path, "wb") as out:
        while chunk := await file.read(1024 * 1024):
            out.write(chunk)
            total_bytes += len(chunk)

    rel_key = f"scans/{scan_id}/raw_video{ext}"
    job.video_object_key = rel_key
    job.video_metadata = {
        "filename": file.filename,
        "size_mb": round(total_bytes / (1024 * 1024), 3),
        "content_type": file.content_type or "video/mp4",
    }
    job.status = "extracting"
    job.progress_pct = 5
    db.commit()

    asyncio.create_task(dispatch_or_run_local_scan(scan_id, rel_key, job.profile))

    loaded = _load_scan_full(db, scan_id)
    assert loaded is not None
    return loaded


@app.post("/api/scans/{scan_id}/reprocess", response_model=ScanJobOut)
async def reprocess_scan(scan_id: str, db: Session = Depends(get_db)) -> ScanJob:
    """Re-run reconstruction on an already uploaded video."""
    job = db.get(ScanJob, scan_id)
    if not job or not job.video_object_key:
        raise HTTPException(status_code=404, detail="Scan or source video not found")
    video_path = settings.storage_dir / job.video_object_key
    if not video_path.exists():
        raise HTTPException(status_code=404, detail="Raw video file is missing from storage")

    job.status = "extracting"
    job.progress_pct = 5
    db.commit()
    asyncio.create_task(dispatch_or_run_local_scan(scan_id, job.video_object_key, job.profile))

    loaded = _load_scan_full(db, scan_id)
    assert loaded is not None
    return loaded


@app.post("/api/scans/{scan_id}/import-bundle", response_model=ScanJobOut)
async def import_bundle(
    scan_id: str,
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
) -> ScanJob:
    """Import a `.zip` reconstruction bundle exported from Colab / Modal GPU."""
    raw = await file.read()
    try:
        import_gpu_bundle_zip(scan_id, raw, db)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    loaded = _load_scan_full(db, scan_id)
    assert loaded is not None
    return loaded


@app.post("/api/scans/{scan_id}/stage-update", response_model=ScanJobOut)
async def stage_update_webhook(
    scan_id: str,
    payload: StageUpdateWebhookIn,
    db: Session = Depends(get_db),
) -> ScanJob:
    """Callback endpoint for Modal / RunPod / Celery GPU workers to report progress."""
    job = db.get(ScanJob, scan_id)
    if not job:
        raise HTTPException(status_code=404, detail="Scan job not found")

    job.status = payload.status
    job.progress_pct = payload.progress_pct
    if payload.status == "ready":
        job.completed_at = datetime.now(timezone.utc)

    db.add(
        StageRun(
            scan_job_id=scan_id,
            stage_name=payload.stage,
            duration_sec=payload.duration_sec,
            vram_peak_gb=payload.vram_peak_gb,
            metrics=payload.metrics,
            error_log=payload.error_log,
        )
    )
    db.commit()

    await event_broker.publish(
        scan_id,
        {
            "scan_id": scan_id,
            "stage": payload.stage,
            "status": payload.status,
            "progress_pct": payload.progress_pct,
            "metrics": payload.metrics,
        },
    )
    loaded = _load_scan_full(db, scan_id)
    assert loaded is not None
    return loaded


@app.post("/api/scans/{scan_id}/artifacts")
async def upload_scan_artifact(
    scan_id: str,
    artifact_type: str = Form(...),
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
) -> dict[str, str]:
    """Receive reconstructed `.spz`, `.ply`, `.glb`, `floorplan.svg`, or `floorplan.json` from GPU worker / Colab."""
    job = db.get(ScanJob, scan_id)
    if not job:
        raise HTTPException(status_code=404, detail="Scan job not found")

    scan_dir = settings.storage_dir / "scans" / scan_id
    scan_dir.mkdir(parents=True, exist_ok=True)
    safe_name = Path(file.filename or f"{artifact_type}.bin").name
    out_path = scan_dir / safe_name
    out_path.write_bytes(await file.read())
    url = f"/storage/scans/{scan_id}/{safe_name}"

    asset = db.scalar(select(SceneAsset).where(SceneAsset.scan_job_id == scan_id))
    if asset is None:
        asset = SceneAsset(scan_job_id=scan_id)
        db.add(asset)

    field_map = {
        "splat": "splat_url",
        "splat_ply": "splat_ply_url",
        "mesh": "mesh_url",
        "floorplan_svg": "floorplan_url",
        "floorplan_json": "floorplan_json_url",
    }
    if artifact_type in field_map:
        setattr(asset, field_map[artifact_type], url)
    if artifact_type == "floorplan_json":
        fp = load_floorplan_json(scan_id)
        if fp:
            asset.estimated_floor_area_sqm = float(fp.get("floor_area_sqm", 0.0))
            asset.bounds_min_max = {"min": fp.get("bounds_min", []), "max": fp.get("bounds_max", [])}
    db.commit()
    return {"artifact_type": artifact_type, "url": url}


@app.get("/api/scans/{scan_id}/events")
async def stream_scan_events(scan_id: str) -> StreamingResponse:
    """Real-time SSE progress stream for a scan job."""
    return StreamingResponse(
        event_broker.subscribe(scan_id),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "Connection": "keep-alive"},
    )


@app.get("/api/scans/{scan_id}/floorplan")
def get_scan_floorplan(scan_id: str) -> dict[str, Any]:
    fp = load_floorplan_json(scan_id)
    if fp is None:
        raise HTTPException(status_code=404, detail="Floorplan data not found for scan")
    return fp


@app.get("/api/scans/{scan_id}/measurements", response_model=list[MeasurementOut])
def list_measurements(scan_id: str, db: Session = Depends(get_db)) -> list[Measurement]:
    asset = db.scalar(select(SceneAsset).where(SceneAsset.scan_job_id == scan_id))
    if not asset:
        raise HTTPException(status_code=404, detail="Scene asset not found")
    return list(db.scalars(select(Measurement).where(Measurement.scene_asset_id == asset.id)).all())


@app.post("/api/scans/{scan_id}/measurements", response_model=MeasurementOut, status_code=201)
def create_measurement(scan_id: str, payload: MeasurementIn, db: Session = Depends(get_db)) -> Measurement:
    asset = db.scalar(select(SceneAsset).where(SceneAsset.scan_job_id == scan_id))
    if not asset:
        raise HTTPException(status_code=404, detail="Scene asset not found")
    m = Measurement(
        scene_asset_id=asset.id,
        type=payload.type,
        label=payload.label.strip(),
        points_3d=payload.points_3d,
        value_metric=payload.value_metric,
    )
    db.add(m)
    db.commit()
    db.refresh(m)
    return m


@app.delete("/api/scans/{scan_id}/measurements/{measurement_id}", status_code=204)
def delete_measurement(scan_id: str, measurement_id: str, db: Session = Depends(get_db)) -> None:
    asset = db.scalar(select(SceneAsset).where(SceneAsset.scan_job_id == scan_id))
    if not asset:
        raise HTTPException(status_code=404, detail="Scene asset not found")
    m = db.scalar(
        select(Measurement).where(Measurement.id == measurement_id, Measurement.scene_asset_id == asset.id)
    )
    if not m:
        raise HTTPException(status_code=404, detail="Measurement not found")
    db.delete(m)
    db.commit()


@app.post("/api/scans/{scan_id}/calibration", response_model=CalibrationOut)
def update_calibration(
    scan_id: str,
    payload: CalibrationUpdateIn,
    db: Session = Depends(get_db),
) -> Calibration:
    """Persist Tier 3 1-click user reference scale calibration without retraining."""
    asset = db.scalar(select(SceneAsset).where(SceneAsset.scan_job_id == scan_id))
    if not asset:
        raise HTTPException(status_code=404, detail="Scene asset not found")

    cal = db.scalar(select(Calibration).where(Calibration.scene_asset_id == asset.id))
    if cal is None:
        cal = Calibration(scene_asset_id=asset.id)
        db.add(cal)

    cal.method = payload.method
    cal.scale_multiplier = payload.scale_multiplier
    cal.reference_points = payload.reference_points
    cal.reference_distance_m = payload.reference_distance_m
    db.commit()
    db.refresh(cal)
    return cal
