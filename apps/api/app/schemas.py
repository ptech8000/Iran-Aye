"""Pydantic request and response schemas for the Ìran-Àyè REST & SSE API."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class StageRunOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    stage_name: str
    duration_sec: float
    vram_peak_gb: float
    metrics: dict[str, Any]
    error_log: str | None = None


class CalibrationOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    method: str
    scale_multiplier: float
    reference_points: list[list[float]]
    reference_distance_m: float | None = None


class CalibrationUpdateIn(BaseModel):
    method: Literal["arkit", "unidepth", "manual_reference", "synthetic_metric", "camera_height_prior"] = "manual_reference"
    scale_multiplier: float = Field(gt=0.05, le=20.0)
    reference_points: list[list[float]] = Field(default_factory=list)
    reference_distance_m: float | None = Field(default=None, gt=0.0)


class MeasurementIn(BaseModel):
    type: Literal["distance", "area", "laser", "height", "note"]
    label: str = Field(min_length=1, max_length=120)
    points_3d: list[list[float]] = Field(min_length=1)
    value_metric: float = Field(ge=0.0)


class MeasurementOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    type: str
    label: str
    points_3d: list[list[float]]
    value_metric: float
    created_at: datetime


class SceneAssetOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    splat_url: str | None = None
    splat_ply_url: str | None = None
    mesh_url: str | None = None
    floorplan_url: str | None = None
    floorplan_json_url: str | None = None
    thumbnail_url: str | None = None
    bounds_min_max: dict[str, Any]
    estimated_floor_area_sqm: float
    calibration: CalibrationOut | None = None
    measurements: list[MeasurementOut] = Field(default_factory=list)


class ScanJobCreateIn(BaseModel):
    title: str = Field(min_length=1, max_length=200)
    profile: Literal["fast", "production"] = "fast"


class ScanJobOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    title: str
    status: str
    progress_pct: int
    profile: str
    video_object_key: str | None = None
    video_metadata: dict[str, Any]
    created_at: datetime
    completed_at: datetime | None = None
    stage_runs: list[StageRunOut] = Field(default_factory=list)
    scene_asset: SceneAssetOut | None = None


class StageUpdateWebhookIn(BaseModel):
    stage: str
    status: str
    progress_pct: int = Field(ge=0, le=100)
    duration_sec: float = 0.0
    vram_peak_gb: float = 0.0
    metrics: dict[str, Any] = Field(default_factory=dict)
    error_log: str | None = None
