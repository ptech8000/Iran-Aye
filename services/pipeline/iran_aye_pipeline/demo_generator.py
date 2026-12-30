"""Deterministic synthetic metric room generator (CPU-only) for demos & end-to-end testing.

Generates a real metric 5.40m x 4.20m x 2.80m furnished Studio Living Room:
- collision.glb (binary glTF 2.0 watertight architectural + furniture mesh with vertex colors)
- scene.spz & scene.ply (dense Gaussian Splat representation sampled across all surfaces)
- floorplan.svg & floorplan.json (exact room polygon, wall dimensions, furniture footprints)
- scene_manifest.json (bounds, area, synthetic stage metrics & camera presets)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from .config import ExportConfig, PipelineConfig
from .schemas import (
    AlignmentStageResult,
    KeyframeStageResult,
    PipelineResult,
    SfMStageResult,
    StageMetricRecord,
    TrainingStageResult,
)
from .stages.s05_export import run_stage_05_export


def _box_mesh(
    center: tuple[float, float, float],
    size: tuple[float, float, float],
    color: tuple[float, float, float],
    open_faces: set[str] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Create a triangulated axis-aligned box with per-vertex colors and optional omitted faces."""
    cx, cy, cz = center
    sx, sy, sz = size[0] / 2.0, size[1] / 2.0, size[2] / 2.0
    omit = open_faces or set()

    # 6 faces defined with outward-pointing winding
    face_defs = {
        "+x": [(cx + sx, cy - sy, cz - sz), (cx + sx, cy + sy, cz - sz), (cx + sx, cy + sy, cz + sz), (cx + sx, cy - sy, cz + sz)],
        "-x": [(cx - sx, cy - sy, cz + sz), (cx - sx, cy + sy, cz + sz), (cx - sx, cy + sy, cz - sz), (cx - sx, cy - sy, cz - sz)],
        "+y": [(cx - sx, cy + sy, cz - sz), (cx - sx, cy + sy, cz + sz), (cx + sx, cy + sy, cz + sz), (cx + sx, cy + sy, cz - sz)],
        "-y": [(cx - sx, cy - sy, cz + sz), (cx - sx, cy - sy, cz - sz), (cx + sx, cy - sy, cz - sz), (cx + sx, cy - sy, cz + sz)],
        "+z": [(cx - sx, cy - sy, cz + sz), (cx + sx, cy - sy, cz + sz), (cx + sx, cy + sy, cz + sz), (cx - sx, cy + sy, cz + sz)],
        "-z": [(cx + sx, cy - sy, cz - sz), (cx - sx, cy - sy, cz - sz), (cx - sx, cy + sy, cz - sz), (cx + sx, cy + sy, cz - sz)],
    }

    verts: list[tuple[float, float, float]] = []
    faces: list[tuple[int, int, int]] = []
    cols: list[tuple[float, float, float]] = []

    shade = {"+y": 1.04, "-y": 0.78, "+x": 0.94, "-x": 0.90, "+z": 0.96, "-z": 0.88}
    for fname, quad in face_defs.items():
        if fname in omit:
            continue
        base = len(verts)
        verts.extend(quad)
        faces.append((base, base + 1, base + 2))
        faces.append((base, base + 2, base + 3))
        s = shade[fname]
        c = (min(1.0, color[0] * s), min(1.0, color[1] * s), min(1.0, color[2] * s))
        cols.extend([c, c, c, c])

    return (
        np.asarray(verts, dtype=np.float32),
        np.asarray(faces, dtype=np.uint32),
        np.asarray(cols, dtype=np.float32),
    )


def _merge_meshes(parts: list[tuple[np.ndarray, np.ndarray, np.ndarray]]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    all_v, all_f, all_c = [], [], []
    offset = 0
    for v, f, c in parts:
        all_v.append(v)
        all_f.append(f + offset)
        all_c.append(c)
        offset += len(v)
    return np.vstack(all_v), np.vstack(all_f), np.vstack(all_c)


def _sample_gaussians_from_mesh(
    vertices: np.ndarray,
    faces: np.ndarray,
    colors: np.ndarray,
    num_samples: int = 28_000,
    seed: int = 1337,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Sample area-weighted surface Gaussians with subtle texture/grain variation."""
    rng = np.random.default_rng(seed)
    v0 = vertices[faces[:, 0]]
    v1 = vertices[faces[:, 1]]
    v2 = vertices[faces[:, 2]]
    areas = 0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1)
    probs = areas / np.maximum(areas.sum(), 1e-8)

    tri_idx = rng.choice(len(faces), size=num_samples, p=probs)
    r1 = np.sqrt(rng.random(num_samples))[:, None]
    r2 = rng.random(num_samples)[:, None]
    w0 = 1.0 - r1
    w1 = r1 * (1.0 - r2)
    w2 = r1 * r2

    pos = w0 * v0[tri_idx] + w1 * v1[tri_idx] + w2 * v2[tri_idx]
    pos += rng.normal(0.0, 0.004, size=pos.shape)

    c0 = colors[faces[tri_idx, 0]]
    c1 = colors[faces[tri_idx, 1]]
    c2 = colors[faces[tri_idx, 2]]
    col = w0 * c0 + w1 * c1 + w2 * c2

    # Add realistic wood grain on floor (y < 0.03) and plaster mottling on walls
    floor_mask = pos[:, 1] < 0.04
    grain = 0.045 * np.sin(pos[floor_mask, 0] * 18.0 + np.sin(pos[floor_mask, 2] * 3.5) * 1.5)
    col[floor_mask] = np.clip(col[floor_mask] + grain[:, None], 0.0, 1.0)
    col += rng.normal(0.0, 0.018, size=col.shape)
    col = np.clip(col, 0.0, 1.0).astype(np.float32)

    opacities = rng.uniform(0.82, 0.98, size=num_samples).astype(np.float32)
    scales = rng.uniform(0.018, 0.042, size=(num_samples, 3)).astype(np.float32)
    rotations = np.zeros((num_samples, 4), dtype=np.float32)
    rotations[:, 0] = 1.0
    return pos.astype(np.float32), col, opacities, scales, rotations


def generate_demo_room(
    output_dir: Path,
    title: str = "Studio Living Room (Demo)",
    num_gaussians: int = 32_000,
) -> PipelineResult:
    """Build a complete metric demo scene (`5.40m x 4.20m x 2.80m`) on CPU."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Room interior bounds: X in [-2.70, +2.70] (5.40m), Z in [-2.10, +2.10] (4.20m), Y in [0.0, 2.80]
    W, D, H = 5.40, 4.20, 2.80
    wall_t = 0.14
    parts: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []

    # Floor slab (warm oak hardwood, top surface exactly at y = 0.0)
    parts.append(_box_mesh((0.0, -0.04, 0.0), (W + 2 * wall_t, 0.08, D + 2 * wall_t), (0.58, 0.42, 0.27)))

    # Ceiling slab (bottom surface at y = 2.80m; clipped cleanly in Dollhouse mode)
    parts.append(_box_mesh((0.0, H + 0.04, 0.0), (W + 2 * wall_t, 0.08, D + 2 * wall_t), (0.91, 0.90, 0.87)))

    # Perimeter walls (warm architectural plaster)
    wall_col = (0.86, 0.84, 0.80)
    accent_wall = (0.31, 0.38, 0.44)  # slate accent wall behind media console
    # North wall (-Z)
    parts.append(_box_mesh((0.0, H / 2, -D / 2 - wall_t / 2), (W + 2 * wall_t, H, wall_t), accent_wall))
    # South wall (+Z) with centered 0.90m x 2.10m doorway opening!
    door_w, door_h = 0.90, 2.10
    side_w = (W - door_w) / 2.0
    parts.append(_box_mesh((-W / 2 + side_w / 2, H / 2, D / 2 + wall_t / 2), (side_w, H, wall_t), wall_col))
    parts.append(_box_mesh((W / 2 - side_w / 2, H / 2, D / 2 + wall_t / 2), (side_w, H, wall_t), wall_col))
    parts.append(_box_mesh((0.0, door_h + (H - door_h) / 2, D / 2 + wall_t / 2), (door_w, H - door_h, wall_t), wall_col))
    # Door frame trim (exact 2.10m calibration reference!)
    frame_col = (0.36, 0.25, 0.17)
    parts.append(_box_mesh((-door_w / 2 - 0.03, door_h / 2, D / 2), (0.06, door_h, 0.16), frame_col))
    parts.append(_box_mesh((door_w / 2 + 0.03, door_h / 2, D / 2), (0.06, door_h, 0.16), frame_col))
    parts.append(_box_mesh((0.0, door_h + 0.03, D / 2), (door_w + 0.12, 0.06, 0.16), frame_col))

    # West wall (-X)
    parts.append(_box_mesh((-W / 2 - wall_t / 2, H / 2, 0.0), (wall_t, H, D), wall_col))
    # East wall (+X) with sunlit window bay
    parts.append(_box_mesh((W / 2 + wall_t / 2, H / 2, 0.0), (wall_t, H, D), wall_col))
    parts.append(_box_mesh((W / 2 - 0.02, 1.55, 0.0), (0.04, 1.45, 2.20), (0.76, 0.87, 0.96)))  # bright window pane
    parts.append(_box_mesh((W / 2 - 0.04, 0.80, 0.0), (0.10, 0.06, 2.30), (0.94, 0.94, 0.94)))  # window sill

    # Baseboards around walls
    bb_col = (0.93, 0.93, 0.91)
    parts.append(_box_mesh((0.0, 0.06, -D / 2 + 0.015), (W, 0.12, 0.03), bb_col))
    parts.append(_box_mesh((-W / 2 + 0.015, 0.06, 0.0), (0.03, 0.12, D), bb_col))
    parts.append(_box_mesh((W / 2 - 0.015, 0.06, 0.0), (0.03, 0.12, D), bb_col))

    # Woven Area Rug (2.80m x 2.00m)
    parts.append(_box_mesh((-0.25, 0.012, 0.10), (2.80, 0.024, 2.00), (0.78, 0.74, 0.68)))

    # Modern 3-Seat Sofa (2.25m wide x 0.92m deep, centered at x=-0.35, z=0.82)
    sofa_col = (0.24, 0.34, 0.42)
    sofa_cushion = (0.29, 0.41, 0.50)
    parts.append(_box_mesh((-0.35, 0.22, 0.82), (2.25, 0.44, 0.92), sofa_col))      # seat base
    parts.append(_box_mesh((-0.35, 0.58, 1.17), (2.25, 0.44, 0.22), sofa_cushion))  # backrest
    parts.append(_box_mesh((-1.37, 0.40, 0.82), (0.22, 0.52, 0.92), sofa_col))      # left arm
    parts.append(_box_mesh((0.67, 0.40, 0.82), (0.22, 0.52, 0.92), sofa_col))       # right arm
    # Accent throw pillows
    parts.append(_box_mesh((-1.05, 0.56, 0.98), (0.38, 0.34, 0.14), (0.82, 0.48, 0.26)))
    parts.append(_box_mesh((0.35, 0.56, 0.98), (0.38, 0.34, 0.14), (0.85, 0.68, 0.32)))

    # Oak Coffee Table (1.20m x 0.65m x 0.42m)
    wood_col = (0.50, 0.33, 0.19)
    parts.append(_box_mesh((-0.35, 0.40, -0.15), (1.20, 0.05, 0.65), wood_col))
    for lx in (-0.88, 0.18):
        for lz in (-0.42, 0.12):
            parts.append(_box_mesh((lx, 0.19, lz), (0.05, 0.38, 0.05), (0.18, 0.18, 0.20)))

    # Media Console + Wall-Mounted Display along North Wall (-Z)
    parts.append(_box_mesh((-0.35, 0.28, -1.80), (1.90, 0.56, 0.46), (0.42, 0.28, 0.18)))
    parts.append(_box_mesh((-0.35, 1.28, -2.02), (1.45, 0.82, 0.05), (0.09, 0.10, 0.13)))

    # Tall Bookshelf along West Wall (-X)
    parts.append(_box_mesh((-2.42, 1.05, -0.35), (0.42, 2.10, 1.35), (0.48, 0.33, 0.21)))
    parts.append(_box_mesh((-2.34, 1.35, -0.55), (0.24, 0.28, 0.42), (0.68, 0.25, 0.22)))  # books cluster
    parts.append(_box_mesh((-2.34, 1.72, -0.15), (0.24, 0.26, 0.46), (0.24, 0.52, 0.46)))

    # Work Desk & Chair near East Window (+X)
    parts.append(_box_mesh((1.88, 0.74, -0.45), (0.76, 0.04, 1.40), (0.65, 0.48, 0.31)))
    for lx in (1.55, 2.21):
        for lz in (-1.10, 0.20):
            parts.append(_box_mesh((lx, 0.36, lz), (0.045, 0.72, 0.045), (0.16, 0.17, 0.20)))
    parts.append(_box_mesh((1.25, 0.44, -0.45), (0.46, 0.06, 0.46), (0.22, 0.25, 0.30)))   # chair seat
    parts.append(_box_mesh((1.05, 0.72, -0.45), (0.06, 0.50, 0.44), (0.22, 0.25, 0.30)))   # chair back

    # Corner Floor Lamp (Northwest corner)
    parts.append(_box_mesh((-2.25, 0.85, -1.65), (0.05, 1.70, 0.05), (0.20, 0.20, 0.22)))
    parts.append(_box_mesh((-2.25, 1.78, -1.65), (0.34, 0.30, 0.34), (0.96, 0.90, 0.74)))

    # Potted Indoor Plant (Southeast corner)
    parts.append(_box_mesh((2.15, 0.24, 1.55), (0.36, 0.48, 0.36), (0.74, 0.42, 0.28)))
    parts.append(_box_mesh((2.15, 0.82, 1.55), (0.58, 0.72, 0.58), (0.21, 0.47, 0.28)))

    mesh_v, mesh_f, mesh_c = _merge_meshes(parts)
    pos, col, op, sc, rot = _sample_gaussians_from_mesh(mesh_v, mesh_f, mesh_c, num_samples=num_gaussians)

    furniture_footprints = [
        {"label": "Sofa", "x": -0.35, "z": 0.82, "width": 2.25, "depth": 0.92},
        {"label": "Coffee Table", "x": -0.35, "z": -0.15, "width": 1.20, "depth": 0.65},
        {"label": "Media Console", "x": -0.35, "z": -1.80, "width": 1.90, "depth": 0.46},
        {"label": "Bookshelf", "x": -2.42, "z": -0.35, "width": 0.42, "depth": 1.35},
        {"label": "Work Desk", "x": 1.88, "z": -0.45, "width": 0.76, "depth": 1.40},
        {"label": "Plant", "x": 2.15, "z": 1.55, "width": 0.52, "depth": 0.52},
    ]

    export_res = run_stage_05_export(
        output_dir=output_dir,
        positions=pos,
        colors=col,
        opacities=op,
        scales=sc,
        rotations=rot,
        mesh_vertices=mesh_v,
        mesh_faces=mesh_f,
        mesh_colors=mesh_c,
        furniture_footprints=furniture_footprints,
        cfg=ExportConfig(),
    )

    # Override floorplan bounds to clean interior room dimensions (5.40m x 4.20m)
    from .stages.s05_export import build_floorplan_from_bounds, generate_floorplan_svg

    interior_fp = build_floorplan_from_bounds(
        bounds_min=[-W / 2, 0.0, -D / 2],
        bounds_max=[W / 2, H, D / 2],
        furniture_footprints=furniture_footprints,
    )
    export_res.floorplan = interior_fp
    (output_dir / "floorplan.json").write_text(interior_fp.model_dump_json(indent=2), encoding="utf-8")
    (output_dir / "floorplan.svg").write_text(generate_floorplan_svg(interior_fp), encoding="utf-8")

    result = PipelineResult(
        profile="demo",
        output_dir=str(output_dir),
        stages=[
            StageMetricRecord(stage_name="01_keyframes", duration_sec=0.4, metrics={"selected": 120, "val": 12}),
            StageMetricRecord(stage_name="02_sfm", duration_sec=0.8, metrics={"backend": "synthetic_metric", "registered_ratio": 1.0}),
            StageMetricRecord(stage_name="03_metric_align", duration_sec=0.2, metrics={"scale_method": "synthetic_metric", "floor_rmse_m": 0.001}),
            StageMetricRecord(stage_name="04_train_splat", duration_sec=1.1, metrics={"psnr_db": 31.4, "ssim": 0.94, "num_gaussians": num_gaussians}),
            StageMetricRecord(stage_name="05_export", duration_sec=0.6, metrics={"spz_mb": export_res.splat_size_mb, "glb_mb": export_res.mesh_size_mb}),
        ],
        keyframes=KeyframeStageResult(
            source_fps=30.0,
            source_resolution=(1920, 1080),
            duration_sec=58.0,
            total_decoded_frames=1740,
            selected_keyframes=[],
            train_count=108,
            val_count=12,
        ),
        sfm=SfMStageResult(
            backend="synthetic_metric",
            total_images=120,
            registered_images=120,
            registration_ratio=1.0,
            num_sparse_points=14800,
            mean_reprojection_error_px=0.42,
            sparse_model_dir=str(output_dir),
        ),
        alignment=AlignmentStageResult(
            scale_method="synthetic_metric",
            scale_multiplier=1.0,
            rotation_matrix_3x3=[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            translation_3=[0.0, 0.0, 0.0],
            floor_plane_inliers=4200,
            floor_rmse_m=0.001,
            manhattan_yaw_deg=0.0,
        ),
        training=TrainingStageResult(
            representation="2dgs",
            iterations=15000,
            num_gaussians=num_gaussians,
            psnr_db=31.4,
            ssim=0.94,
            lpips=0.09,
            vram_peak_gb=0.0,
            checkpoint_path="",
            passed_quality_gates=True,
        ),
        export=export_res,
    )

    manifest: dict[str, Any] = {
        "title": title,
        "room_dimensions_m": {"width": W, "depth": D, "height": H},
        "doorway_reference_m": {"height": door_h, "width": door_w, "z": D / 2},
        "default_camera": {"position": [3.8, 3.4, 3.9], "target": [0.0, 0.9, 0.0]},
        "result": result.to_dict(),
    }
    (output_dir / "scene_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return result
