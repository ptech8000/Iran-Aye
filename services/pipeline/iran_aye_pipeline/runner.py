"""End-to-end 5-stage pipeline orchestrator with structured progress callbacks."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Callable

import numpy as np

from .config import PipelineConfig
from .schemas import PipelineResult, StageMetricRecord
from .stages.s01_keyframes import run_stage_01_keyframes
from .stages.s02_sfm import parse_colmap_points3d_txt, run_stage_02_sfm
from .stages.s03_metric_align import run_stage_03_metric_align
from .stages.s04_train_splat import run_stage_04_train_splat
from .stages.s05_export import run_stage_05_export

ProgressCallback = Callable[[str, str, int, dict[str, Any] | None], None]


def run_pipeline(
    video_path: Path,
    output_dir: Path,
    config: PipelineConfig | None = None,
    progress_callback: ProgressCallback | None = None,
) -> PipelineResult:
    """Execute all 5 stages from raw phone video to `.spz`, `.glb`, and 2D floorplan."""
    cfg = config or PipelineConfig.from_profile("fast")
    work_dir = Path(output_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    result = PipelineResult(profile=cfg.profile, output_dir=str(work_dir))

    def _emit(stage: str, status: str, pct: int, metrics: dict[str, Any] | None = None) -> None:
        if progress_callback:
            progress_callback(stage, status, pct, metrics)

    # Stage 1 — Keyframe Selection
    _emit("01_keyframes", "extracting", 10, None)
    t0 = time.perf_counter()
    kf_res = run_stage_01_keyframes(Path(video_path), work_dir, cfg.keyframes)
    result.keyframes = kf_res
    result.stages.append(
        StageMetricRecord(
            stage_name="01_keyframes",
            duration_sec=round(time.perf_counter() - t0, 2),
            metrics={"selected": len(kf_res.selected_keyframes), "val": kf_res.val_count},
        )
    )

    # Stage 2 — SfM (HLOC + pycolmap/GLOMAP + MASt3R fallback)
    _emit("02_sfm", "sfm", 30, {"selected_keyframes": len(kf_res.selected_keyframes)})
    t0 = time.perf_counter()
    sfm_res = run_stage_02_sfm(work_dir / "images", work_dir, cfg.sfm)
    result.sfm = sfm_res
    result.stages.append(
        StageMetricRecord(
            stage_name="02_sfm",
            duration_sec=round(time.perf_counter() - t0, 2),
            metrics={
                "backend": sfm_res.backend,
                "registration_ratio": sfm_res.registration_ratio,
                "num_sparse_points": sfm_res.num_sparse_points,
            },
        )
    )

    # Stage 3 — Gravity Alignment & Metric Scale Recovery
    _emit("03_metric_align", "aligning", 50, {"registered_images": sfm_res.registered_images})
    t0 = time.perf_counter()
    p3d_txt = Path(sfm_res.sparse_model_dir) / "points3D.txt"
    pts_xyz, pts_rgb = parse_colmap_points3d_txt(p3d_txt) if p3d_txt.exists() else (
        np.zeros((0, 3), dtype=np.float32),
        np.zeros((0, 3), dtype=np.float32),
    )
    aligned_xyz, align_res = run_stage_03_metric_align(pts_xyz, work_dir, cfg.metric_align)
    result.alignment = align_res
    result.stages.append(
        StageMetricRecord(
            stage_name="03_metric_align",
            duration_sec=round(time.perf_counter() - t0, 2),
            metrics={
                "scale_multiplier": align_res.scale_multiplier,
                "floor_rmse_m": align_res.floor_rmse_m,
                "manhattan_yaw_deg": align_res.manhattan_yaw_deg,
            },
        )
    )

    # Stage 4 — 2DGS / 3DGS Training
    _emit("04_train_splat", "training", 70, {"scale_multiplier": align_res.scale_multiplier})
    t0 = time.perf_counter()
    train_res = run_stage_04_train_splat(aligned_xyz, pts_rgb, work_dir, cfg.splat, cfg.quality_gates)
    result.training = train_res
    result.stages.append(
        StageMetricRecord(
            stage_name="04_train_splat",
            duration_sec=round(time.perf_counter() - t0, 2),
            vram_peak_gb=train_res.vram_peak_gb,
            metrics={
                "psnr_db": train_res.psnr_db,
                "ssim": train_res.ssim,
                "num_gaussians": train_res.num_gaussians,
            },
        )
    )

    # Stage 5 — Export (.spz, .glb, 2D Floorplan)
    _emit("05_export", "exporting", 90, {"psnr_db": train_res.psnr_db})
    t0 = time.perf_counter()
    import torch

    ckpt = torch.load(train_res.checkpoint_path, map_location="cpu", weights_only=False)
    pos = ckpt["means"].numpy()
    col = np.clip(ckpt["colors"].numpy(), 0.0, 1.0)
    op = 1.0 / (1.0 + np.exp(-ckpt["opacities"].numpy()))
    sc = np.exp(ckpt["scales"].numpy())
    rot = ckpt["quats"].numpy()

    # Fallback planar proxy bounding mesh if Open3D TSDF depth rendering wasn't run
    bmin = pos.min(axis=0)
    bmax = pos.max(axis=0)
    from .demo_generator import _box_mesh

    center = tuple(((bmin + bmax) / 2.0).tolist())
    size = tuple(np.maximum(bmax - bmin, 0.5).tolist())
    mv, mf, mc = _box_mesh(center, size, (0.85, 0.85, 0.87))

    exp_res = run_stage_05_export(
        output_dir=work_dir,
        positions=pos,
        colors=col,
        opacities=op,
        scales=sc,
        rotations=rot,
        mesh_vertices=mv,
        mesh_faces=mf,
        mesh_colors=mc,
        furniture_footprints=[],
        cfg=cfg.export,
    )
    result.export = exp_res
    result.stages.append(
        StageMetricRecord(
            stage_name="05_export",
            duration_sec=round(time.perf_counter() - t0, 2),
            metrics={"spz_mb": exp_res.splat_size_mb, "glb_mb": exp_res.mesh_size_mb},
        )
    )

    _emit("complete", "ready", 100, {"floor_area_sqm": exp_res.floorplan.floor_area_sqm})
    return result
