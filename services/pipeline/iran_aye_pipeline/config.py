"""Pipeline hardware profiles, stage parameters, and quality gates."""

from __future__ import annotations

from typing import Literal
from pydantic import BaseModel, Field


class KeyframeConfig(BaseModel):
    target_frames: int = Field(default=160, ge=16, le=400)
    max_long_edge: int = Field(default=1600, ge=640, le=2560)
    min_laplacian_var: float = Field(default=45.0, ge=0.0)
    min_optical_flow_px: float = Field(default=6.0, ge=0.0)
    val_split_ratio: float = Field(default=0.10, ge=0.0, le=0.3)


class SfMConfig(BaseModel):
    feature_extractor: Literal["superpoint", "disk", "sift"] = "superpoint"
    matcher: Literal["lightglue", "superglue", "nn"] = "lightglue"
    retrieval_pairs: int = Field(default=25, ge=5, le=80)
    mapper: Literal["pycolmap", "glomap"] = "pycolmap"
    min_registration_ratio: float = Field(default=0.80, ge=0.1, le=1.0)
    enable_mast3r_fallback: bool = True


class MetricAlignConfig(BaseModel):
    depth_model: Literal["unidepth_v2", "depth_anything_v2_metric", "depth_pro"] = "unidepth_v2"
    depth_sample_frames: int = Field(default=24, ge=4, le=80)
    ransac_iterations: int = Field(default=1000, ge=100, le=10000)
    floor_inlier_threshold: float = Field(default=0.04, gt=0.0)
    enable_manhattan_wall_align: bool = True


class SplatTrainConfig(BaseModel):
    representation: Literal["2dgs", "3dgs_depth_normal"] = "2dgs"
    iterations: int = Field(default=15_000, ge=500, le=50_000)
    max_gaussians: int = Field(default=600_000, ge=10_000, le=2_000_000)
    use_mcmc: bool = True
    use_bilateral_grid: bool = True
    lambda_ssim: float = Field(default=0.20, ge=0.0, le=1.0)
    lambda_depth: float = Field(default=0.15, ge=0.0, le=2.0)
    lambda_normal: float = Field(default=0.05, ge=0.0, le=2.0)
    lambda_opacity_entropy: float = Field(default=0.01, ge=0.0, le=1.0)


class ExportConfig(BaseModel):
    min_opacity: float = Field(default=0.03, ge=0.0, le=0.5)
    tsdf_voxel_size_m: float = Field(default=0.025, gt=0.005, le=0.2)
    tsdf_sdf_trunc_m: float = Field(default=0.08, gt=0.01, le=0.5)
    target_mesh_triangles: int = Field(default=80_000, ge=1_000, le=500_000)
    floorplan_slice_min_y: float = Field(default=1.0, ge=0.2, le=2.5)
    floorplan_slice_max_y: float = Field(default=1.5, ge=0.3, le=3.0)
    floorplan_grid_res_m: float = Field(default=0.04, gt=0.01, le=0.25)


class QualityGates(BaseModel):
    min_psnr_db: float = 26.0
    min_ssim: float = 0.85
    max_lpips: float = 0.20
    max_spz_mb: float = 25.0
    max_glb_mb: float = 8.0


class PipelineConfig(BaseModel):
    profile: Literal["fast", "production"] = "fast"
    keyframes: KeyframeConfig = Field(default_factory=KeyframeConfig)
    sfm: SfMConfig = Field(default_factory=SfMConfig)
    metric_align: MetricAlignConfig = Field(default_factory=MetricAlignConfig)
    splat: SplatTrainConfig = Field(default_factory=SplatTrainConfig)
    export: ExportConfig = Field(default_factory=ExportConfig)
    quality_gates: QualityGates = Field(default_factory=QualityGates)

    @classmethod
    def from_profile(cls, profile: str = "fast") -> "PipelineConfig":
        if profile == "production":
            return cls(
                profile="production",
                keyframes=KeyframeConfig(target_frames=200, max_long_edge=1600),
                splat=SplatTrainConfig(iterations=20_000, max_gaussians=1_000_000),
            )
        return cls(
            profile="fast",
            keyframes=KeyframeConfig(target_frames=100, max_long_edge=1280),
            splat=SplatTrainConfig(iterations=10_000, max_gaussians=400_000),
        )
