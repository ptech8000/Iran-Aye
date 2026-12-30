"""Structured data contracts passed between pipeline stages and the API."""

from __future__ import annotations

from typing import Any
from pydantic import BaseModel, Field


class KeyframeInfo(BaseModel):
    index: int
    timestamp_sec: float
    filename: str
    sharpness_laplacian: float
    optical_flow_px: float
    split: str = "train"  # "train" | "val"


class KeyframeStageResult(BaseModel):
    source_fps: float
    source_resolution: tuple[int, int]
    duration_sec: float
    total_decoded_frames: int
    selected_keyframes: list[KeyframeInfo]
    train_count: int
    val_count: int


class SfMStageResult(BaseModel):
    backend: str  # "hloc_pycolmap" | "glomap" | "mast3r_fallback"
    total_images: int
    registered_images: int
    registration_ratio: float
    num_sparse_points: int
    mean_reprojection_error_px: float
    sparse_model_dir: str


class AlignmentStageResult(BaseModel):
    scale_method: str  # "arkit" | "unidepth_v2" | "manual_reference" | "synthetic_metric"
    scale_multiplier: float
    rotation_matrix_3x3: list[list[float]]
    translation_3: list[float]
    floor_plane_inliers: int
    floor_rmse_m: float
    manhattan_yaw_deg: float


class TrainingStageResult(BaseModel):
    representation: str
    iterations: int
    num_gaussians: int
    psnr_db: float
    ssim: float
    lpips: float
    vram_peak_gb: float
    checkpoint_path: str
    passed_quality_gates: bool


class WallSegment2D(BaseModel):
    x1: float
    z1: float
    x2: float
    z2: float
    length_m: float


class FloorplanData(BaseModel):
    bounds_min: list[float]  # [minX, minY, minZ]
    bounds_max: list[float]  # [maxX, maxY, maxZ]
    floor_area_sqm: float
    perimeter_m: float
    ceiling_height_m: float
    polygon_xz: list[list[float]]
    walls: list[WallSegment2D]
    furniture_footprints: list[dict[str, Any]] = Field(default_factory=list)


class ExportStageResult(BaseModel):
    splat_spz_path: str | None = None
    splat_ply_path: str | None = None
    mesh_glb_path: str
    floorplan_svg_path: str
    floorplan_json_path: str
    splat_size_mb: float
    mesh_size_mb: float
    mesh_triangle_count: int
    floorplan: FloorplanData


class StageMetricRecord(BaseModel):
    stage_name: str
    duration_sec: float
    vram_peak_gb: float = 0.0
    metrics: dict[str, Any] = Field(default_factory=dict)


class PipelineResult(BaseModel):
    profile: str
    output_dir: str
    stages: list[StageMetricRecord] = Field(default_factory=list)
    keyframes: KeyframeStageResult | None = None
    sfm: SfMStageResult | None = None
    alignment: AlignmentStageResult | None = None
    training: TrainingStageResult | None = None
    export: ExportStageResult | None = None

    def to_dict(self) -> dict[str, Any]:
        return self.model_dump()
