"""End-to-end 5-stage pipeline orchestrator supporting both CUDA GPU and real Local CPU reconstruction."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np

from .config import PipelineConfig
from .schemas import PipelineResult, SfMStageResult, StageMetricRecord, TrainingStageResult
from .stages.local_sfm import run_local_opencv_sfm_and_mvs
from .stages.s01_keyframes import run_stage_01_keyframes
from .stages.s02_sfm import parse_colmap_points3d_txt, run_stage_02_sfm
from .stages.s03_metric_align import estimate_metric_depths_from_colmap, run_stage_03_metric_align
from .stages.s04_train_splat import run_stage_04_train_splat
from .stages.s05_export import (
    build_voxel_surface_mesh,
    estimate_surface_splat_scales,
    extract_tsdf_mesh_open3d,
    run_stage_05_export,
)

ProgressCallback = Callable[[str, str, int, dict[str, Any] | None], None]


def _cuda_available() -> bool:
    try:
        import torch

        return bool(torch.cuda.is_available())
    except ImportError:
        return False


def run_pipeline(
    video_path: Path,
    output_dir: Path,
    config: PipelineConfig | None = None,
    progress_callback: ProgressCallback | None = None,
) -> PipelineResult:
    """Execute all 5 stages from raw phone video to `.spz`, `.glb`, and 2D floorplan.

    Automatically uses:
    - Full CUDA path (`HLOC/pycolmap` + `gsplat` 2DGS/3DGS) when NVIDIA CUDA + GPU libs are present.
    - Real Local CPU path (`OpenCV SIFT Incremental SfM` + `Left-Right Consistent StereoSGBM` +
      `Camera-Up Gravity Alignment` + `Colored Voxel Surface Mesh` + `2D Contour Floorplan`) on CPU machines.
    """
    cfg = config or PipelineConfig.from_profile("fast")
    work_dir = Path(output_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    result = PipelineResult(profile=cfg.profile, output_dir=str(work_dir))

    def _emit(stage: str, status: str, pct: int, metrics: dict[str, Any] | None = None) -> None:
        if progress_callback:
            progress_callback(stage, status, pct, metrics)

    # Stage 1 — Intelligent Video Keyframing
    _emit("01_keyframes", "extracting", 10, None)
    t0 = time.perf_counter()
    kf_res = run_stage_01_keyframes(Path(video_path), work_dir, cfg.keyframes)
    result.keyframes = kf_res
    result.stages.append(
        StageMetricRecord(
            stage_name="01_keyframes",
            duration_sec=round(time.perf_counter() - t0, 2),
            metrics={
                "selected": len(kf_res.selected_keyframes),
                "val": kf_res.val_count,
                "resolution": list(kf_res.source_resolution),
                "duration_sec": kf_res.duration_sec,
            },
        )
    )

    use_gpu_stack = _cuda_available()
    camera_centers: np.ndarray | None = None
    camera_ups: np.ndarray | None = None

    # Stage 2 — SfM (HLOC/pycolmap on GPU, or real OpenCV SIFT + StereoSGBM on CPU)
    _emit("02_sfm", "sfm", 28, {"selected_keyframes": len(kf_res.selected_keyframes)})
    t0 = time.perf_counter()
    if use_gpu_stack:
        try:
            sfm_res = run_stage_02_sfm(work_dir / "images", work_dir, cfg.sfm)
            p3d_txt = Path(sfm_res.sparse_model_dir) / "points3D.txt"
            pts_xyz, pts_rgb = parse_colmap_points3d_txt(p3d_txt) if p3d_txt.exists() else (
                np.zeros((0, 3), dtype=np.float32),
                np.zeros((0, 3), dtype=np.float32),
            )
        except RuntimeError:
            use_gpu_stack = False

    if not use_gpu_stack:
        local_out = run_local_opencv_sfm_and_mvs(
            images_dir=work_dir / "images",
            work_dir=work_dir,
            max_keyframes=80 if cfg.profile == "fast" else 110,
            progress_cb=lambda msg, pct: _emit("02_sfm", "sfm", pct, {"detail": msg}),
        )
        pts_xyz = local_out.points_xyz
        pts_rgb = local_out.points_rgb
        camera_centers = local_out.camera_centers
        camera_ups = local_out.camera_up_vectors
        sfm_res = SfMStageResult(
            backend="opencv_sift_stereosgbm_cpu",
            total_images=local_out.total_images,
            registered_images=local_out.registered_images,
            registration_ratio=round(local_out.registered_images / max(local_out.total_images, 1), 4),
            num_sparse_points=local_out.sparse_point_count,
            mean_reprojection_error_px=local_out.mean_reprojection_error_px,
            sparse_model_dir=local_out.sparse_model_dir,
        )

    result.sfm = sfm_res
    result.stages.append(
        StageMetricRecord(
            stage_name="02_sfm",
            duration_sec=round(time.perf_counter() - t0, 2),
            metrics={
                "backend": sfm_res.backend,
                "registered_images": sfm_res.registered_images,
                "total_images": sfm_res.total_images,
                "registration_ratio": sfm_res.registration_ratio,
                "num_points": int(len(pts_xyz)),
                "mean_reproj_px": sfm_res.mean_reprojection_error_px,
            },
        )
    )

    # Stage 3 — Gravity Alignment, Depth-Anything-V2 Metric Scale & Manhattan Walls
    _emit("03_metric_align", "aligning", 62, {"registered_images": sfm_res.registered_images, "points": len(pts_xyz)})
    t0 = time.perf_counter()
    sfm_depths, metric_depths = None, None
    if use_gpu_stack:
        sfm_depths, metric_depths, cam_c, cam_u = estimate_metric_depths_from_colmap(
            sparse_model_dir=Path(sfm_res.sparse_model_dir),
            images_dir=work_dir / "images",
            points_xyz=pts_xyz,
            sample_frames=cfg.metric_align.depth_sample_frames,
        )
        if cam_c is not None:
            camera_centers = cam_c
        if cam_u is not None:
            camera_ups = cam_u

    aligned_xyz, align_res = run_stage_03_metric_align(
        pts_xyz,
        work_dir,
        cfg.metric_align,
        sfm_depths=sfm_depths,
        metric_depths=metric_depths,
        camera_centers=camera_centers,
        camera_up_vectors=camera_ups,
        scale_method="depth_anything_v2_metric" if metric_depths is not None else "camera_height_prior",
    )
    result.alignment = align_res
    result.stages.append(
        StageMetricRecord(
            stage_name="03_metric_align",
            duration_sec=round(time.perf_counter() - t0, 2),
            metrics={
                "scale_method": align_res.scale_method,
                "scale_multiplier": align_res.scale_multiplier,
                "floor_rmse_m": align_res.floor_rmse_m,
                "manhattan_yaw_deg": align_res.manhattan_yaw_deg,
            },
        )
    )

    # Stage 4 — 2DGS / 3DGS Training (CUDA gsplat if available; density-calibrated surface splats on CPU)
    _emit("04_train_splat", "training", 76, {"scale_multiplier": align_res.scale_multiplier})
    t0 = time.perf_counter()
    if use_gpu_stack:
        try:
            train_res = run_stage_04_train_splat(
                aligned_xyz,
                pts_rgb,
                work_dir,
                cfg.splat,
                cfg.quality_gates,
                sparse_model_dir=Path(sfm_res.sparse_model_dir),
                images_dir=work_dir / "images",
                alignment_R=np.asarray(align_res.rotation_matrix_3x3, dtype=np.float32),
                alignment_t=np.asarray(align_res.translation_3, dtype=np.float32),
                alignment_scale=align_res.scale_multiplier,
            )
            import torch

            ckpt = torch.load(train_res.checkpoint_path, map_location="cpu", weights_only=False)
            pos = ckpt["means"].numpy()
            col = np.clip(ckpt["colors"].numpy(), 0.0, 1.0)
            op = 1.0 / (1.0 + np.exp(-ckpt["opacities"].numpy()))
            sc = np.exp(ckpt["scales"].numpy())
            rot = ckpt["quats"].numpy()
        except RuntimeError:
            use_gpu_stack = False

    if not use_gpu_stack:
        pos = aligned_xyz.astype(np.float32)
        col = np.clip(pts_rgb, 0.0, 1.0).astype(np.float32)
        op = np.full(len(pos), 0.92, dtype=np.float32)
        sc = estimate_surface_splat_scales(pos)
        rot = np.zeros((len(pos), 4), dtype=np.float32)
        rot[:, 0] = 1.0
        train_res = TrainingStageResult(
            representation="mvs_surface_splats_cpu",
            iterations=0,
            num_gaussians=int(len(pos)),
            psnr_db=0.0,
            ssim=0.0,
            lpips=0.0,
            vram_peak_gb=0.0,
            checkpoint_path="",
            passed_quality_gates=len(pos) >= 500,
        )

    result.training = train_res
    result.stages.append(
        StageMetricRecord(
            stage_name="04_train_splat",
            duration_sec=round(time.perf_counter() - t0, 2),
            vram_peak_gb=train_res.vram_peak_gb,
            metrics={
                "representation": train_res.representation,
                "num_gaussians": train_res.num_gaussians,
                "psnr_db": train_res.psnr_db,
            },
        )
    )

    # Stage 5 — Export Smooth Open3D TSDF Mesh (GPU) or Colored Voxel Surface Mesh (CPU) + .spz + 2D Floorplan
    _emit("05_export", "exporting", 90, {"num_gaussians": int(len(pos))})
    t0 = time.perf_counter()
    tsdf_mesh = extract_tsdf_mesh_open3d(
        work_dir / "tsdf_views.npz",
        voxel_size_m=cfg.export.tsdf_voxel_size_m,
        sdf_trunc_m=cfg.export.tsdf_sdf_trunc_m,
        target_triangles=cfg.export.target_mesh_triangles,
    )
    if tsdf_mesh is not None:
        mv, mf, mc = tsdf_mesh
    else:
        mv, mf, mc = build_voxel_surface_mesh(pos, col, voxel_size_m=0.09, max_voxels_per_axis=92)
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
            metrics={
                "spz_mb": exp_res.splat_size_mb,
                "glb_mb": exp_res.mesh_size_mb,
                "triangles": exp_res.mesh_triangle_count,
                "floor_area_sqm": exp_res.floorplan.floor_area_sqm,
            },
        )
    )

    (work_dir / "scene_manifest.json").write_text(json.dumps(result.to_dict(), indent=2), encoding="utf-8")
    _emit("complete", "ready", 100, {"floor_area_sqm": exp_res.floorplan.floor_area_sqm})
    return result
