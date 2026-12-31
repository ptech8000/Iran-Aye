"""Stage 3 — Gravity Alignment (Camera-Up + Floor Plane RANSAC), Manhattan Wall Alignment & Metric Scale."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ..config import MetricAlignConfig
from ..schemas import AlignmentStageResult


def rotation_between_vectors(v_from: np.ndarray, v_to: np.ndarray) -> np.ndarray:
    """Compute exact 3x3 Rodrigues rotation matrix R such that R @ v_from = v_to."""
    a = np.asarray(v_from, dtype=np.float64)
    b = np.asarray(v_to, dtype=np.float64)
    a = a / (np.linalg.norm(a) + 1e-12)
    b = b / (np.linalg.norm(b) + 1e-12)

    cross = np.cross(a, b)
    dot = float(np.clip(np.dot(a, b), -1.0, 1.0))
    if np.linalg.norm(cross) < 1e-9:
        if dot > 0:
            return np.eye(3, dtype=np.float64)
        ortho = np.array([1.0, 0.0, 0.0]) if abs(a[0]) < 0.9 else np.array([0.0, 0.0, 1.0])
        axis = np.cross(a, ortho)
        axis /= np.linalg.norm(axis)
        return 2.0 * np.outer(axis, axis) - np.eye(3)

    k = np.array(
        [
            [0.0, -cross[2], cross[1]],
            [cross[2], 0.0, -cross[0]],
            [-cross[1], cross[0], 0.0],
        ],
        dtype=np.float64,
    )
    return np.eye(3) + k + (k @ k) * ((1.0 - dot) / (np.dot(cross, cross) + 1e-12))


def fit_floor_plane_ransac(
    points_xyz: np.ndarray,
    iterations: int = 1000,
    inlier_threshold: float = 0.04,
    up_hint: np.ndarray | None = None,
    max_tilt_from_hint_deg: float = 35.0,
    seed: int = 42,
) -> tuple[np.ndarray, float, int, float]:
    """Fit the dominant horizontal floor plane (normal, offset d where n·p + d = 0) via RANSAC."""
    pts = np.asarray(points_xyz, dtype=np.float64)
    if len(pts) < 3:
        return np.array([0.0, 1.0, 0.0]), 0.0, len(pts), 0.0

    up_ref = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    if up_hint is not None and np.linalg.norm(up_hint) > 1e-6:
        up_ref = np.asarray(up_hint, dtype=np.float64) / np.linalg.norm(up_hint)

    heights = pts @ up_ref
    h_cut = np.percentile(heights, 45)
    candidates = pts[heights <= h_cut]
    if len(candidates) < 20:
        candidates = pts

    cos_max_tilt = float(np.cos(np.radians(max_tilt_from_hint_deg)))
    rng = np.random.default_rng(seed)
    n_cand = len(candidates)
    best_inliers = 0
    best_normal = up_ref.copy()
    best_d = -float(np.percentile(heights, 5))

    for _ in range(iterations):
        idx = rng.choice(n_cand, size=3, replace=False)
        p0, p1, p2 = candidates[idx]
        normal = np.cross(p1 - p0, p2 - p0)
        norm = np.linalg.norm(normal)
        if norm < 1e-9:
            continue
        normal /= norm
        if np.dot(normal, up_ref) < 0:
            normal = -normal
        if up_hint is not None and float(np.dot(normal, up_ref)) < cos_max_tilt:
            continue
        d = -float(np.dot(normal, p0))
        dists = np.abs(candidates @ normal + d)
        inliers = int(np.sum(dists < inlier_threshold))
        if inliers > best_inliers:
            best_inliers = inliers
            best_normal = normal
            best_d = d

    dists_all = np.abs(pts @ best_normal + best_d)
    mask = dists_all < inlier_threshold
    inlier_pts = pts[mask]
    if len(inlier_pts) >= 3:
        centroid = inlier_pts.mean(axis=0)
        _, _, vh = np.linalg.svd(inlier_pts - centroid, full_matrices=False)
        refined_normal = vh[-1]
        if np.dot(refined_normal, up_ref) < 0:
            refined_normal = -refined_normal
        if up_hint is not None and float(np.dot(refined_normal, up_ref)) < cos_max_tilt:
            refined_normal = up_ref
        refined_d = -float(np.dot(refined_normal, centroid))
        rmse = float(np.sqrt(np.mean((inlier_pts @ refined_normal + refined_d) ** 2)))
        return refined_normal, refined_d, int(len(inlier_pts)), rmse

    return best_normal, best_d, best_inliers, 0.0


def estimate_manhattan_yaw(points_aligned_y: np.ndarray, bin_deg: float = 1.0) -> float:
    """Estimate primary wall yaw angle (degrees, in [-45, 45)) to align walls to X/Z axes."""
    pts = np.asarray(points_aligned_y, dtype=np.float64)
    band = pts[(pts[:, 1] > 0.4) & (pts[:, 1] < 2.2)]
    if len(band) < 30:
        band = pts
    if len(band) < 10:
        return 0.0

    rng = np.random.default_rng(7)
    sample = band[rng.choice(len(band), size=min(600, len(band)), replace=False)]
    xz = sample[:, [0, 2]]

    diffs = xz[:, None, :] - xz[None, :, :]
    dists = np.hypot(diffs[:, :, 0], diffs[:, :, 1])
    np.fill_diagonal(dists, np.inf)
    nn_idx = np.argmin(dists, axis=1)
    tangents = xz[nn_idx] - xz
    lengths = np.hypot(tangents[:, 0], tangents[:, 1])
    valid = lengths > 1e-4
    if not np.any(valid):
        return 0.0

    angles_deg = np.degrees(np.arctan2(tangents[valid, 1], tangents[valid, 0]))
    folded = np.mod(angles_deg, 90.0)
    bins = int(round(90.0 / bin_deg))
    hist, edges = np.histogram(folded, bins=bins, range=(0.0, 90.0))
    dominant = float(0.5 * (edges[np.argmax(hist)] + edges[np.argmax(hist) + 1]))
    if dominant >= 45.0:
        dominant -= 90.0
    return dominant


def fit_metric_scale_from_depths(
    sfm_depths: np.ndarray,
    metric_depths: np.ndarray,
    min_depth_m: float = 0.25,
    max_depth_m: float = 15.0,
) -> float:
    """Compute robust metric scale factor s = median(D_metric / D_sfm) with MAD rejection."""
    d_sfm = np.asarray(sfm_depths, dtype=np.float64).reshape(-1)
    d_met = np.asarray(metric_depths, dtype=np.float64).reshape(-1)
    valid = (
        (d_sfm > 1e-4)
        & (d_met >= min_depth_m)
        & (d_met <= max_depth_m)
        & np.isfinite(d_sfm)
        & np.isfinite(d_met)
    )
    if not np.any(valid):
        return 1.0

    ratios = d_met[valid] / d_sfm[valid]
    med = float(np.median(ratios))
    mad = float(np.median(np.abs(ratios - med))) + 1e-6
    inliers = ratios[np.abs(ratios - med) <= 2.5 * 1.4826 * mad]
    if len(inliers) == 0:
        return med
    return float(np.median(inliers))


def estimate_metric_scale_from_camera_height(
    aligned_points_y: np.ndarray,
    aligned_camera_y: np.ndarray,
    assumed_handheld_height_m: float = 1.45,
) -> float:
    """Estimate approximate metric scale from handheld phone height above the floor plane."""
    if len(aligned_camera_y) == 0 or len(aligned_points_y) < 10:
        return 1.0
    floor_y = float(np.percentile(aligned_points_y, 3))
    cam_y = float(np.median(aligned_camera_y))
    raw_height = cam_y - floor_y
    if raw_height <= 1e-3:
        span_y = float(np.percentile(aligned_points_y, 97) - floor_y)
        return float(np.clip(2.6 / max(span_y, 0.1), 0.1, 25.0))
    return float(np.clip(assumed_handheld_height_m / raw_height, 0.1, 25.0))


def compute_reference_scale(
    point_a: tuple[float, float, float] | list[float],
    point_b: tuple[float, float, float] | list[float],
    known_distance_m: float,
) -> float:
    """Tier 3: 1-click user calibration scale multiplier from two picked 3D points."""
    if known_distance_m <= 0:
        raise ValueError("known_distance_m must be > 0")
    measured = float(np.linalg.norm(np.asarray(point_b, dtype=np.float64) - np.asarray(point_a, dtype=np.float64)))
    if measured <= 1e-6:
        raise ValueError("Calibration reference points are too close together.")
    return known_distance_m / measured


def apply_alignment_transform(
    points_xyz: np.ndarray,
    rotation_3x3: np.ndarray,
    translation_3: np.ndarray,
    scale: float,
) -> np.ndarray:
    """Transform points into canonical gravity-aligned, Y-up metric coordinates."""
    pts = np.asarray(points_xyz, dtype=np.float64)
    return (pts @ rotation_3x3.T) * scale + translation_3


def estimate_metric_depths_from_colmap(
    sparse_model_dir: Path,
    images_dir: Path,
    points_xyz: np.ndarray,
    sample_frames: int = 16,
) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None, np.ndarray | None]:
    """Extract camera centers/ups from COLMAP and estimate Tier-2 metric scale using
    `Depth-Anything-V2-Metric-Indoor-Small-hf` when `transformers` + CUDA are available.

    Returns (sfm_depths, metric_depths, camera_centers, camera_up_vectors).
    """
    cam_file = sparse_model_dir / "cameras.txt"
    img_file = sparse_model_dir / "images.txt"
    if not cam_file.exists() or not img_file.exists():
        return None, None, None, None

    try:
        from scipy.spatial.transform import Rotation
    except ImportError:
        return None, None, None, None

    cameras: dict[int, tuple[int, int, float, float, float, float]] = {}
    for line in cam_file.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        p = line.split()
        cid, model = int(p[0]), p[1]
        w, h = int(p[2]), int(p[3])
        if model == "PINHOLE":
            fx, fy, cx, cy = float(p[4]), float(p[5]), float(p[6]), float(p[7])
        else:
            fx = fy = float(p[4])
            cx, cy = float(p[5]), float(p[6])
        cameras[cid] = (w, h, fx, fy, cx, cy)

    entries: list[tuple[np.ndarray, np.ndarray, int, str]] = []
    lines = [
        ln.strip()
        for ln in img_file.read_text(encoding="utf-8").splitlines()
        if ln.strip() and not ln.startswith("#")
    ]
    for i in range(0, len(lines), 2):
        p = lines[i].split()
        if len(p) < 10:
            continue
        qw, qx, qy, qz = float(p[1]), float(p[2]), float(p[3]), float(p[4])
        tx, ty, tz = float(p[5]), float(p[6]), float(p[7])
        cid = int(p[8])
        name = p[9]
        if cid not in cameras:
            continue
        R = Rotation.from_quat([qx, qy, qz, qw]).as_matrix()
        t = np.array([tx, ty, tz], dtype=np.float64)
        entries.append((R, t, cid, name))

    if not entries:
        return None, None, None, None

    cam_centers = np.array([(-R.T @ t) for R, t, _, _ in entries], dtype=np.float64)
    cam_ups = np.array([(R.T @ np.array([0.0, -1.0, 0.0])) for R, _, _, _ in entries], dtype=np.float64)

    # Try Tier-2 Zero-Shot Indoor Metric Depth (Depth Anything V2 Metric Indoor)
    try:
        import torch
        from PIL import Image
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation

        if not torch.cuda.is_available() or len(points_xyz) < 20:
            return None, None, cam_centers, cam_ups

        model_id = "depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf"
        device = torch.device("cuda")
        processor = AutoImageProcessor.from_pretrained(model_id)
        model = AutoModelForDepthEstimation.from_pretrained(model_id).to(device).eval()

        step = max(1, len(entries) // max(sample_frames, 1))
        sampled = entries[::step][:sample_frames]

        sfm_d_list: list[np.ndarray] = []
        met_d_list: list[np.ndarray] = []
        pts = np.asarray(points_xyz, dtype=np.float64)

        with torch.inference_mode():
            for R, t, cid, name in sampled:
                img_path = images_dir / name
                if not img_path.exists():
                    continue
                pil_img = Image.open(img_path).convert("RGB")
                inputs = processor(images=pil_img, return_tensors="pt").to(device)
                pred_depth = model(**inputs).predicted_depth
                pred_depth = torch.nn.functional.interpolate(
                    pred_depth.unsqueeze(1),
                    size=(pil_img.height, pil_img.width),
                    mode="bilinear",
                    align_corners=False,
                ).squeeze().cpu().numpy()

                w, h, fx, fy, cx, cy = cameras[cid]
                sx, sy = pil_img.width / float(w), pil_img.height / float(h)
                x_cam = (R @ pts.T).T + t.reshape(1, 3)
                in_front = x_cam[:, 2] > 0.1
                if not np.any(in_front):
                    continue
                xc = x_cam[in_front]
                u = np.round((fx * xc[:, 0] / xc[:, 2] + cx) * sx).astype(np.int32)
                v = np.round((fy * xc[:, 1] / xc[:, 2] + cy) * sy).astype(np.int32)
                inside = (u >= 0) & (u < pil_img.width) & (v >= 0) & (v < pil_img.height)
                if not np.any(inside):
                    continue
                sfm_d_list.append(xc[inside, 2])
                met_d_list.append(pred_depth[v[inside], u[inside]])

        if sfm_d_list:
            return np.concatenate(sfm_d_list), np.concatenate(met_d_list), cam_centers, cam_ups
    except Exception:
        pass

    return None, None, cam_centers, cam_ups


def run_stage_03_metric_align(
    points_xyz: np.ndarray,
    work_dir: Path,
    cfg: MetricAlignConfig,
    sfm_depths: np.ndarray | None = None,
    metric_depths: np.ndarray | None = None,
    camera_centers: np.ndarray | None = None,
    camera_up_vectors: np.ndarray | None = None,
    scale_method: str = "unidepth_v2",
) -> tuple[np.ndarray, AlignmentStageResult]:
    """Align 3D geometry to Y-up floor (y=0), Manhattan walls, and metric scale."""
    pts = np.asarray(points_xyz, dtype=np.float64)

    up_hint: np.ndarray | None = None
    if camera_up_vectors is not None and len(camera_up_vectors) > 0:
        mean_up = np.mean(np.asarray(camera_up_vectors, dtype=np.float64), axis=0)
        if np.linalg.norm(mean_up) > 1e-5:
            up_hint = mean_up / np.linalg.norm(mean_up)

    if sfm_depths is not None and metric_depths is not None:
        scale = fit_metric_scale_from_depths(sfm_depths, metric_depths)
    else:
        scale = 1.0

    span_est = float(np.max(np.ptp(pts * scale, axis=0))) if len(pts) else 1.0
    adaptive_thresh = max(cfg.floor_inlier_threshold, span_est * 0.012)
    normal, _d, inliers, rmse = fit_floor_plane_ransac(
        pts * scale,
        iterations=cfg.ransac_iterations,
        inlier_threshold=adaptive_thresh,
        up_hint=up_hint,
    )
    r_gravity = rotation_between_vectors(normal, np.array([0.0, 1.0, 0.0]))
    pts_y_up = (pts * scale) @ r_gravity.T

    if sfm_depths is None and camera_centers is not None and len(camera_centers) > 0:
        cams_y_up = (np.asarray(camera_centers, dtype=np.float64) * scale) @ r_gravity.T
        scale = estimate_metric_scale_from_camera_height(pts_y_up[:, 1], cams_y_up[:, 1])
        pts_y_up = (pts * scale) @ r_gravity.T
        scale_method = "camera_height_prior"
        rmse = rmse * scale

    floor_y = float(np.percentile(pts_y_up[:, 1], 3)) if len(pts_y_up) else 0.0
    pts_y_up[:, 1] -= floor_y

    yaw_deg = estimate_manhattan_yaw(pts_y_up) if cfg.enable_manhattan_wall_align else 0.0
    yaw_rad = np.radians(-yaw_deg)
    c, s = float(np.cos(yaw_rad)), float(np.sin(yaw_rad))
    r_yaw = np.array([[c, 0.0, -s], [0.0, 1.0, 0.0], [s, 0.0, c]], dtype=np.float64)

    r_total = r_yaw @ r_gravity
    pts_aligned = (pts * scale) @ r_total.T
    floor_y_final = float(np.percentile(pts_aligned[:, 1], 3)) if len(pts_aligned) else 0.0
    center_x = float(np.median(pts_aligned[:, 0])) if len(pts_aligned) else 0.0
    center_z = float(np.median(pts_aligned[:, 2])) if len(pts_aligned) else 0.0
    translation = np.array([-center_x, -floor_y_final, -center_z], dtype=np.float64)
    pts_aligned = pts_aligned + translation

    result = AlignmentStageResult(
        scale_method=scale_method,
        scale_multiplier=round(float(scale), 6),
        rotation_matrix_3x3=[[round(float(v), 6) for v in row] for row in r_total],
        translation_3=[round(float(v), 6) for v in translation],
        floor_plane_inliers=inliers,
        floor_rmse_m=round(float(rmse), 5),
        manhattan_yaw_deg=round(float(yaw_deg), 2),
    )
    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    (work_dir / "alignment_transform.json").write_text(result.model_dump_json(indent=2), encoding="utf-8")
    return pts_aligned.astype(np.float32), result
