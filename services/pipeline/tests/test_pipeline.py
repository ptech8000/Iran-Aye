"""Unit & integration tests for the Ìran-Àyè 5-stage CV pipeline."""

from __future__ import annotations

import gzip
import json
import struct
from pathlib import Path

import numpy as np
import pytest

from iran_aye_pipeline.config import KeyframeConfig, MetricAlignConfig, QualityGates
from iran_aye_pipeline.demo_generator import generate_demo_room
from iran_aye_pipeline.eval.metrics import (
    compute_psnr,
    compute_relative_distance_error,
    compute_ssim_simple,
    evaluate_quality_gates,
)
from iran_aye_pipeline.stages.s01_keyframes import (
    compute_laplacian_sharpness,
    select_keyframes_from_scores,
)
from iran_aye_pipeline.stages.s03_metric_align import (
    compute_reference_scale,
    fit_floor_plane_ransac,
    fit_metric_scale_from_depths,
    rotation_between_vectors,
    run_stage_03_metric_align,
)


def test_laplacian_sharpness_distinguishes_blur():
    rng = np.random.default_rng(0)
    sharp = np.zeros((64, 64), dtype=np.float32)
    sharp[::4, :] = 255.0
    sharp[:, ::4] = 255.0
    blurred = np.full((64, 64), 128.0, dtype=np.float32) + rng.normal(0, 0.5, (64, 64)).astype(np.float32)
    assert compute_laplacian_sharpness(sharp) > compute_laplacian_sharpness(blurred) * 50


def test_keyframe_selection_respects_budget_and_val_split():
    n = 120
    sharpness = [80.0 + (i % 7) * 15.0 for i in range(n)]
    flow = [12.0] * n
    timestamps = [i * 0.2 for i in range(n)]
    cfg = KeyframeConfig(target_frames=30, min_laplacian_var=40.0, min_optical_flow_px=5.0, val_split_ratio=0.10)
    selected = select_keyframes_from_scores(sharpness, flow, timestamps, cfg)
    assert 20 <= len(selected) <= 30
    val_frames = [k for k in selected if k.split == "val"]
    assert len(val_frames) >= 2


def test_ransac_gravity_alignment_recovers_tilted_floor(tmp_path: Path):
    rng = np.random.default_rng(42)
    # Create a horizontal floor (y=0) + walls, then tilt by 22 degrees around X and scale by 0.4
    floor_x = rng.uniform(-2.5, 2.5, 600)
    floor_z = rng.uniform(-2.0, 2.0, 600)
    floor_pts = np.column_stack([floor_x, np.zeros_like(floor_x), floor_z])
    wall_pts = np.column_stack([np.full(200, 2.5), rng.uniform(0.1, 2.6, 200), rng.uniform(-2.0, 2.0, 200)])
    pts_metric = np.vstack([floor_pts, wall_pts])

    theta = np.radians(22.0)
    rx = np.array([[1, 0, 0], [0, np.cos(theta), -np.sin(theta)], [0, np.sin(theta), np.cos(theta)]])
    tilted_unscaled = (pts_metric @ rx.T) * 0.4 + np.array([1.2, -3.5, 0.7])

    # Simulated metric depth pairs with scale = 2.5 (1 / 0.4)
    sfm_d = rng.uniform(0.5, 2.0, 200)
    met_d = sfm_d * 2.5 + rng.normal(0, 0.02, 200)
    met_d[:10] = 12.0  # outliers

    scale = fit_metric_scale_from_depths(sfm_d, met_d)
    assert scale == pytest.approx(2.5, rel=0.05)

    aligned, res = run_stage_03_metric_align(
        tilted_unscaled,
        work_dir=tmp_path / "align_test",
        cfg=MetricAlignConfig(ransac_iterations=400, enable_manhattan_wall_align=False),
        sfm_depths=sfm_d,
        metric_depths=met_d,
    )
    assert res.scale_multiplier == pytest.approx(2.5, rel=0.05)
    # After alignment, floor points should sit near y=0
    floor_y_spread = float(np.std(aligned[:600, 1]))
    assert floor_y_spread < 0.03


def test_reference_scale_calibration_and_metrics():
    mult = compute_reference_scale([0.0, 0.0, 0.0], [0.0, 1.75, 0.0], known_distance_m=2.10)
    assert mult == pytest.approx(1.2, rel=1e-4)

    img = np.linspace(0.0, 1.0, 64 * 64, dtype=np.float32).reshape(64, 64)
    noisy = np.clip(img + 0.02, 0.0, 1.0)
    assert compute_psnr(noisy, img) > 30.0
    assert compute_ssim_simple(noisy, img) > 0.95

    err = compute_relative_distance_error([2.08, 5.34], [2.10, 5.40])
    assert err["mean_rel_error_pct"] < 1.5

    gates = evaluate_quality_gates(29.0, 0.90, 0.14, QualityGates(), spz_size_mb=12.0, glb_size_mb=3.5)
    assert gates["passed"] is True


def test_demo_room_generator_produces_valid_glb_spz_and_floorplan(tmp_path: Path):
    res = generate_demo_room(tmp_path / "demo", num_gaussians=2500)
    assert res.export is not None
    glb_path = Path(res.export.mesh_glb_path)
    spz_path = Path(res.export.splat_spz_path or "")
    svg_path = Path(res.export.floorplan_svg_path)
    fp_json = Path(res.export.floorplan_json_path)

    # Verify binary glTF 2.0 magic ("glTF")
    glb_bytes = glb_path.read_bytes()
    magic, version, length = struct.unpack("<III", glb_bytes[:12])
    assert magic == 0x46546C67
    assert version == 2
    assert length == len(glb_bytes)

    # Verify SPZ gzip + NGSP header magic
    with gzip.open(spz_path, "rb") as gz:
        spz_hdr = gz.read(16)
    spz_magic, spz_ver, num_pts = struct.unpack("<III", spz_hdr[:12])
    assert spz_magic == 0x5053474E
    assert spz_ver == 2
    assert num_pts > 1000

    # Verify exact room area (5.40m * 4.20m = 22.68 m^2)
    fp_data = json.loads(fp_json.read_text(encoding="utf-8"))
    assert fp_data["floor_area_sqm"] == pytest.approx(22.68, abs=0.05)
    assert "<svg" in svg_path.read_text(encoding="utf-8")
