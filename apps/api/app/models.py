"""SQLAlchemy ORM models matching Section 5 of the Ìran-Àyè architecture."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Any

from sqlalchemy import JSON, DateTime, Float, ForeignKey, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column, relationship

from .db import Base


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _uuid() -> str:
    return str(uuid.uuid4())


class ScanJob(Base):
    __tablename__ = "scan_jobs"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    title: Mapped[str] = mapped_column(String(200), nullable=False)
    status: Mapped[str] = mapped_column(String(32), default="queued", nullable=False)
    progress_pct: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    profile: Mapped[str] = mapped_column(String(32), default="fast", nullable=False)
    video_object_key: Mapped[str | None] = mapped_column(String(512), nullable=True)
    video_metadata: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    stage_runs: Mapped[list["StageRun"]] = relationship(
        back_populates="scan_job", cascade="all, delete-orphan", order_by="StageRun.created_at"
    )
    scene_asset: Mapped["SceneAsset | None"] = relationship(
        back_populates="scan_job", cascade="all, delete-orphan", uselist=False
    )


class StageRun(Base):
    __tablename__ = "stage_runs"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    scan_job_id: Mapped[str] = mapped_column(ForeignKey("scan_jobs.id", ondelete="CASCADE"), index=True)
    stage_name: Mapped[str] = mapped_column(String(64), nullable=False)
    duration_sec: Mapped[float] = mapped_column(Float, default=0.0)
    vram_peak_gb: Mapped[float] = mapped_column(Float, default=0.0)
    metrics: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    error_log: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)

    scan_job: Mapped["ScanJob"] = relationship(back_populates="stage_runs")


class SceneAsset(Base):
    __tablename__ = "scene_assets"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    scan_job_id: Mapped[str] = mapped_column(ForeignKey("scan_jobs.id", ondelete="CASCADE"), unique=True)
    splat_url: Mapped[str | None] = mapped_column(String(512), nullable=True)
    splat_ply_url: Mapped[str | None] = mapped_column(String(512), nullable=True)
    mesh_url: Mapped[str | None] = mapped_column(String(512), nullable=True)
    floorplan_url: Mapped[str | None] = mapped_column(String(512), nullable=True)
    floorplan_json_url: Mapped[str | None] = mapped_column(String(512), nullable=True)
    thumbnail_url: Mapped[str | None] = mapped_column(String(512), nullable=True)
    bounds_min_max: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    estimated_floor_area_sqm: Mapped[float] = mapped_column(Float, default=0.0)

    scan_job: Mapped["ScanJob"] = relationship(back_populates="scene_asset")
    calibration: Mapped["Calibration | None"] = relationship(
        back_populates="scene_asset", cascade="all, delete-orphan", uselist=False
    )
    measurements: Mapped[list["Measurement"]] = relationship(
        back_populates="scene_asset", cascade="all, delete-orphan", order_by="Measurement.created_at"
    )


class Calibration(Base):
    __tablename__ = "calibrations"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    scene_asset_id: Mapped[str] = mapped_column(ForeignKey("scene_assets.id", ondelete="CASCADE"), unique=True)
    method: Mapped[str] = mapped_column(String(32), default="unidepth", nullable=False)
    scale_multiplier: Mapped[float] = mapped_column(Float, default=1.0, nullable=False)
    reference_points: Mapped[list[list[float]]] = mapped_column(JSON, default=list)
    reference_distance_m: Mapped[float | None] = mapped_column(Float, nullable=True)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, onupdate=_utcnow)

    scene_asset: Mapped["SceneAsset"] = relationship(back_populates="calibration")


class Measurement(Base):
    __tablename__ = "measurements"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    scene_asset_id: Mapped[str] = mapped_column(ForeignKey("scene_assets.id", ondelete="CASCADE"), index=True)
    type: Mapped[str] = mapped_column(String(32), nullable=False)  # distance | area | laser | height | note
    label: Mapped[str] = mapped_column(String(120), nullable=False)
    points_3d: Mapped[list[list[float]]] = mapped_column(JSON, nullable=False)
    value_metric: Mapped[float] = mapped_column(Float, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)

    scene_asset: Mapped["SceneAsset"] = relationship(back_populates="measurements")
