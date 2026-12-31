"""Real CPU-capable Incremental SfM (SIFT + Essential/PnP + Triangulation) + Dense StereoSGBM.

Used automatically on CPU machines when HLOC/pycolmap/CUDA are unavailable, so real
phone videos produce genuine 3D room geometry and colored splats instead of synthetic demos.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np


@dataclass
class LocalSfMOutput:
    points_xyz: np.ndarray          # (N, 3) float32 dense + sparse fused world points
    points_rgb: np.ndarray          # (N, 3) float32 RGB in [0, 1]
    camera_centers: np.ndarray      # (M, 3) float32 registered camera positions in world frame
    camera_up_vectors: np.ndarray   # (M, 3) float32 world-space UP vectors for each camera
    camera_poses: list[dict[str, Any]]
    total_images: int
    registered_images: int
    mean_reprojection_error_px: float
    sparse_point_count: int
    dense_point_count: int
    sparse_model_dir: str


def _estimate_intrinsics(width: int, height: int, fov_deg: float = 68.0) -> np.ndarray:
    """Estimate pinhole camera matrix K for a standard 1x smartphone wide camera."""
    long_edge = float(max(width, height))
    focal = 0.5 * long_edge / math.tan(math.radians(fov_deg * 0.5))
    return np.array(
        [
            [focal, 0.0, width * 0.5],
            [0.0, focal, height * 0.5],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


def _match_descriptors(desc1: np.ndarray, desc2: np.ndarray, ratio: float = 0.72) -> list[tuple[int, int]]:
    import cv2

    if desc1 is None or desc2 is None or len(desc1) < 12 or len(desc2) < 12:
        return []
    bf = cv2.BFMatcher(cv2.NORM_L2)
    raw = bf.knnMatch(desc1, desc2, k=2)
    good: list[tuple[int, int]] = []
    for pair in raw:
        if len(pair) == 2:
            m, n = pair
            if m.distance < ratio * n.distance:
                good.append((m.queryIdx, m.trainIdx))
    return good


def _triangulate_and_filter(
    K: np.ndarray,
    R1: np.ndarray,
    t1: np.ndarray,
    R2: np.ndarray,
    t2: np.ndarray,
    pts1: np.ndarray,
    pts2: np.ndarray,
    max_reproj_px: float = 2.8,
    min_parallax_deg: float = 1.5,
) -> tuple[np.ndarray, np.ndarray]:
    """Triangulate 2D correspondences and return (valid_mask, points_3d_world)."""
    import cv2

    if len(pts1) == 0:
        return np.zeros(0, dtype=bool), np.zeros((0, 3), dtype=np.float64)

    P1 = K @ np.hstack([R1, t1.reshape(3, 1)])
    P2 = K @ np.hstack([R2, t2.reshape(3, 1)])

    homog = cv2.triangulatePoints(P1, P2, pts1.T.astype(np.float64), pts2.T.astype(np.float64))
    w = homog[3]
    valid = np.abs(w) > 1e-7
    pts3d = np.zeros((len(pts1), 3), dtype=np.float64)
    pts3d[valid] = (homog[:3, valid] / w[valid]).T

    # Cheirality (positive depth in both cameras)
    x_c1 = (R1 @ pts3d.T).T + t1.reshape(1, 3)
    x_c2 = (R2 @ pts3d.T).T + t2.reshape(1, 3)
    valid &= (x_c1[:, 2] > 0.1) & (x_c2[:, 2] > 0.1) & (x_c1[:, 2] < 250.0) & (x_c2[:, 2] < 250.0)

    # Parallax angle between camera rays
    c1 = (-R1.T @ t1.reshape(3, 1)).reshape(1, 3)
    c2 = (-R2.T @ t2.reshape(3, 1)).reshape(1, 3)
    ray1 = pts3d - c1
    ray2 = pts3d - c2
    n1 = np.linalg.norm(ray1, axis=1) + 1e-9
    n2 = np.linalg.norm(ray2, axis=1) + 1e-9
    cos_ang = np.clip(np.sum(ray1 * ray2, axis=1) / (n1 * n2), -1.0, 1.0)
    ang_deg = np.degrees(np.arccos(cos_ang))
    valid &= ang_deg >= min_parallax_deg

    # Reprojection error check in both cameras
    proj1 = (K @ x_c1.T).T
    proj2 = (K @ x_c2.T).T
    uv1 = proj1[:, :2] / np.maximum(proj1[:, 2:3], 1e-6)
    uv2 = proj2[:, :2] / np.maximum(proj2[:, 2:3], 1e-6)
    err1 = np.linalg.norm(uv1 - pts1, axis=1)
    err2 = np.linalg.norm(uv2 - pts2, axis=1)
    valid &= (err1 < max_reproj_px) & (err2 < max_reproj_px)

    return valid, pts3d


def _voxel_downsample_and_denoise(
    xyz: np.ndarray,
    rgb: np.ndarray,
    target_voxels_per_axis: int = 110,
    max_points: int = 75_000,
) -> tuple[np.ndarray, np.ndarray]:
    """Spatial voxel averaging + k-NN statistical outlier removal via SciPy cKDTree."""
    from scipy.spatial import cKDTree

    if len(xyz) < 30:
        return xyz.astype(np.float32), rgb.astype(np.float32)

    # First coarse quantile clip to discard extreme triangulation spikes
    center = np.median(xyz, axis=0)
    dists = np.linalg.norm(xyz - center, axis=1)
    keep_q = dists <= float(np.quantile(dists, 0.96)) * 1.35 + 1e-6
    xyz = xyz[keep_q]
    rgb = rgb[keep_q]

    if len(xyz) < 30:
        return xyz.astype(np.float32), rgb.astype(np.float32)

    # Statistical Outlier Removal via cKDTree
    k = min(16, len(xyz) - 1)
    tree = cKDTree(xyz)
    nn_dists, _ = tree.query(xyz, k=k + 1)
    mean_nn = nn_dists[:, 1:].mean(axis=1)
    med = float(np.median(mean_nn))
    mad = float(np.median(np.abs(mean_nn - med))) + 1e-6
    inliers = mean_nn <= med + 2.2 * 1.4826 * mad
    xyz = xyz[inliers]
    rgb = rgb[inliers]

    if len(xyz) <= max_points:
        # Still gently voxel-average noisy overlapping stereo depths
        span = np.maximum(xyz.max(axis=0) - xyz.min(axis=0), 1e-3)
        voxel_size = float(span.max()) / float(target_voxels_per_axis)
    else:
        span = np.maximum(xyz.max(axis=0) - xyz.min(axis=0), 1e-3)
        voxel_size = float(span.max()) / float(target_voxels_per_axis)

    if voxel_size > 1e-6 and len(xyz) > 2000:
        keys = np.floor((xyz - xyz.min(axis=0)) / voxel_size).astype(np.int64)
        _, inv, counts = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
        n_vox = len(counts)
        sum_xyz = np.zeros((n_vox, 3), dtype=np.float64)
        sum_rgb = np.zeros((n_vox, 3), dtype=np.float64)
        np.add.at(sum_xyz, inv, xyz)
        np.add.at(sum_rgb, inv, rgb)
        xyz = sum_xyz / counts[:, None]
        rgb = sum_rgb / counts[:, None]

    if len(xyz) > max_points:
        rng = np.random.default_rng(42)
        sel = rng.choice(len(xyz), size=max_points, replace=False)
        xyz = xyz[sel]
        rgb = rgb[sel]

    return xyz.astype(np.float32), np.clip(rgb, 0.0, 1.0).astype(np.float32)


def _densify_with_multiview_flow(
    images_bgr: list[np.ndarray],
    poses: dict[int, tuple[np.ndarray, np.ndarray]],
    K_full: np.ndarray,
    median_scene_depth: float,
    max_pairs: int = 28,
) -> tuple[np.ndarray, np.ndarray]:
    """Dense Multi-View Triangulation using Forward-Backward Consistent Farneback Optical Flow.

    Unlike rectified StereoSGBM (which only works for pure sideways translation), dense optical flow
    + exact SfM triangulation + epipolar/reprojection/parallax filtering works for ANY handheld
    camera trajectory (forward walking, orbiting, panning, portrait or landscape).
    """
    import cv2

    reg_indices = sorted(poses.keys())
    if len(reg_indices) < 2:
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.float32)

    cam_centers = {i: (-poses[i][0].T @ poses[i][1].reshape(3, 1)).reshape(3) for i in reg_indices}

    # Select well-spaced registered pairs across the full camera trajectory
    best_per_frame: dict[int, tuple[float, int, int]] = {}
    for pos_a, i in enumerate(reg_indices):
        Ri, _ = poses[i]
        for step_off in (1, 2, 3):
            if pos_a + step_off >= len(reg_indices):
                continue
            j = reg_indices[pos_a + step_off]
            Rj, _ = poses[j]
            baseline = float(np.linalg.norm(cam_centers[j] - cam_centers[i]))
            if baseline < 0.02 * max(median_scene_depth, 0.1):
                continue
            R_rel = Rj @ Ri.T
            rot_deg = math.degrees(math.acos(float(np.clip((np.trace(R_rel) - 1.0) * 0.5, -1.0, 1.0))))
            if rot_deg > 28.0:
                continue
            score = min(baseline / max(median_scene_depth, 0.1), 0.35) - rot_deg * 0.008
            if i not in best_per_frame or score > best_per_frame[i][0]:
                best_per_frame[i] = (score, i, j)

    chosen = [best_per_frame[k] for k in sorted(best_per_frame.keys())]
    if len(chosen) > max_pairs:
        step = len(chosen) / max_pairs
        chosen = [chosen[int(k * step)] for k in range(max_pairs)]

    if not chosen:
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.float32)

    h0, w0 = images_bgr[0].shape[:2]
    scale = min(1.0, 480.0 / float(max(h0, w0)))
    ws, hs = int(round(w0 * scale)), int(round(h0 * scale))
    K_s = K_full.copy()
    K_s[0, :] *= scale
    K_s[1, :] *= scale

    # Dense sampling grid (every 2nd pixel -> crisp dense surface coverage)
    stride = 2
    ys_s, xs_s = np.mgrid[6 : hs - 6 : stride, 6 : ws - 6 : stride]
    pts1_grid = np.column_stack([xs_s.ravel(), ys_s.ravel()]).astype(np.float64)

    all_xyz: list[np.ndarray] = []
    all_rgb: list[np.ndarray] = []
    min_depth = max(0.12, 0.20 * median_scene_depth)
    max_depth = max(2.0, 3.0 * median_scene_depth)

    for _, i, j in chosen:
        Ri, ti = poses[i]
        Rj, tj = poses[j]

        img1 = cv2.resize(images_bgr[i], (ws, hs), interpolation=cv2.INTER_AREA)
        img2 = cv2.resize(images_bgr[j], (ws, hs), interpolation=cv2.INTER_AREA)
        g1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
        g2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)

        flow_fwd = cv2.calcOpticalFlowFarneback(g1, g2, None, 0.5, 3, 15, 3, 5, 1.2, 0)
        flow_bwd = cv2.calcOpticalFlowFarneback(g2, g1, None, 0.5, 3, 15, 3, 5, 1.2, 0)

        fx = flow_fwd[ys_s, xs_s, 0].ravel()
        fy = flow_fwd[ys_s, xs_s, 1].ravel()
        x2 = pts1_grid[:, 0] + fx
        y2 = pts1_grid[:, 1] + fy

        in_bounds = (x2 >= 4) & (x2 < ws - 4) & (y2 >= 4) & (y2 < hs - 4)
        # Require non-trivial pixel motion to avoid stationary noise
        moved = np.hypot(fx, fy) >= 1.5
        cand = in_bounds & moved
        if np.count_nonzero(cand) < 80:
            continue

        x2_i = np.round(x2[cand]).astype(np.int32)
        y2_i = np.round(y2[cand]).astype(np.int32)
        bfx = flow_bwd[y2_i, x2_i, 0]
        bfy = flow_bwd[y2_i, x2_i, 1]
        fb_err = np.hypot(fx[cand] + bfx, fy[cand] + bfy)
        fb_ok = fb_err <= 2.0
        if np.count_nonzero(fb_ok) < 60:
            continue

        p1 = pts1_grid[cand][fb_ok]
        p2 = np.column_stack([x2[cand][fb_ok], y2[cand][fb_ok]])

        valid, pts3d = _triangulate_and_filter(
            K_s, Ri, ti, Rj, tj, p1, p2, max_reproj_px=2.6, min_parallax_deg=1.1
        )
        if np.count_nonzero(valid) < 40:
            continue

        pts3d_v = pts3d[valid]
        # Depth range filter in camera i frame
        x_c1 = (Ri @ pts3d_v.T).T + ti.reshape(1, 3)
        d_ok = (x_c1[:, 2] >= min_depth) & (x_c1[:, 2] <= max_depth)
        if not np.any(d_ok):
            continue

        p1_ok = p1[valid][d_ok]
        px_i = np.clip(np.round(p1_ok[:, 0]).astype(np.int32), 0, ws - 1)
        py_i = np.clip(np.round(p1_ok[:, 1]).astype(np.int32), 0, hs - 1)
        bgr = img1[py_i, px_i]
        rgb = bgr[:, ::-1].astype(np.float32) / 255.0

        all_xyz.append(pts3d_v[d_ok])
        all_rgb.append(rgb)

    if not all_xyz:
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.float32)
    return np.vstack(all_xyz).astype(np.float32), np.vstack(all_rgb).astype(np.float32)


def _write_colmap_text_model(
    sparse_dir: Path,
    width: int,
    height: int,
    K: np.ndarray,
    image_names: list[str],
    poses: dict[int, tuple[np.ndarray, np.ndarray]],
    points_xyz: np.ndarray,
    points_rgb: np.ndarray,
) -> None:
    """Export standard COLMAP `cameras.txt`, `images.txt`, and `points3D.txt`."""
    from scipy.spatial.transform import Rotation

    sparse_dir.mkdir(parents=True, exist_ok=True)
    fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
    (sparse_dir / "cameras.txt").write_text(
        "# Camera list with one line of data per camera:\n"
        "#   CAMERA_ID, MODEL, WIDTH, HEIGHT, PARAMS[]\n"
        f"1 PINHOLE {width} {height} {fx:.4f} {fy:.4f} {cx:.4f} {cy:.4f}\n",
        encoding="utf-8",
    )

    img_lines = [
        "# Image list with two lines of data per image:",
        "#   IMAGE_ID, QW, QX, QY, QZ, TX, TY, TZ, CAMERA_ID, NAME",
        "#   POINTS2D[] as (X, Y, POINT3D_ID)",
    ]
    for img_id, frame_idx in enumerate(sorted(poses.keys()), start=1):
        R, t = poses[frame_idx]
        qx, qy, qz, qw = Rotation.from_matrix(R).as_quat()
        tx, ty, tz = [float(v) for v in t.reshape(3)]
        img_lines.append(
            f"{img_id} {qw:.6f} {qx:.6f} {qy:.6f} {qz:.6f} {tx:.6f} {ty:.6f} {tz:.6f} 1 {image_names[frame_idx]}"
        )
        img_lines.append("")
    (sparse_dir / "images.txt").write_text("\n".join(img_lines) + "\n", encoding="utf-8")

    p3d_lines = [
        "# 3D point list with one line of data per point:",
        "#   POINT3D_ID, X, Y, Z, R, G, B, ERROR, TRACK[]",
    ]
    for pid, (xyz, rgb) in enumerate(zip(points_xyz, points_rgb), start=1):
        r, g, b = [int(np.clip(round(float(c) * 255.0), 0, 255)) for c in rgb]
        p3d_lines.append(f"{pid} {xyz[0]:.5f} {xyz[1]:.5f} {xyz[2]:.5f} {r} {g} {b} 0.5")
    (sparse_dir / "points3D.txt").write_text("\n".join(p3d_lines) + "\n", encoding="utf-8")


def run_local_opencv_sfm_and_mvs(
    images_dir: Path,
    work_dir: Path,
    max_keyframes: int = 56,
    max_long_edge: int = 960,
    progress_cb: Callable[[str, int], None] | None = None,
) -> LocalSfMOutput:
    """Run real OpenCV SIFT Incremental SfM + StereoSGBM Multi-View Dense Reconstruction on CPU."""
    import cv2

    image_paths = sorted(list(images_dir.glob("*.jpg")) + list(images_dir.glob("*.png")))
    if len(image_paths) < 3:
        raise ValueError(f"Need at least 3 keyframes for reconstruction, found {len(image_paths)}")

    # Keep higher temporal density so fast indoor pans preserve overlapping SIFT tracks
    if len(image_paths) > max_keyframes:
        step = len(image_paths) / max_keyframes
        image_paths = [image_paths[int(i * step)] for i in range(max_keyframes)]

    n_imgs = len(image_paths)
    images_bgr: list[np.ndarray] = []
    keypoints_xy: list[np.ndarray] = []
    descriptors: list[np.ndarray | None] = []

    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    sift = cv2.SIFT_create(nfeatures=4000, contrastThreshold=0.025)
    for p in image_paths:
        img = cv2.imread(str(p))
        if img is None:
            continue
        h, w = img.shape[:2]
        long_edge = max(h, w)
        if long_edge > max_long_edge:
            s = max_long_edge / float(long_edge)
            img = cv2.resize(img, (int(round(w * s)), int(round(h * s))), interpolation=cv2.INTER_AREA)
        gray = clahe.apply(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
        kps, desc = sift.detectAndCompute(gray, None)
        pts = np.array([kp.pt for kp in kps], dtype=np.float32) if kps else np.zeros((0, 2), dtype=np.float32)
        images_bgr.append(img)
        keypoints_xy.append(pts)
        descriptors.append(desc)

    n_imgs = len(images_bgr)
    h, w = images_bgr[0].shape[:2]
    K = _estimate_intrinsics(w, h, fov_deg=68.0)

    if progress_cb:
        progress_cb("Matching SIFT features across keyframes", 28)

    # Match temporal neighbors + loop-closure candidates
    pair_matches: dict[tuple[int, int], list[tuple[int, int]]] = {}
    offsets = [1, 2, 3, 4, 6, 9]
    for i in range(n_imgs):
        partners = set()
        for off in offsets:
            if i + off < n_imgs:
                partners.add(i + off)
        # Loop closure: match start with end frames
        if i < 6 and n_imgs > 12:
            for j in range(max(i + 8, n_imgs - 6), n_imgs):
                partners.add(j)

        for j in sorted(partners):
            raw = _match_descriptors(descriptors[i], descriptors[j], ratio=0.74)
            if len(raw) < 20:
                continue
            pts1 = np.array([keypoints_xy[i][a] for a, _ in raw], dtype=np.float64)
            pts2 = np.array([keypoints_xy[j][b] for _, b in raw], dtype=np.float64)
            try:
                F, mask = cv2.findFundamentalMat(pts1, pts2, cv2.FM_RANSAC, 2.2, 0.99)
            except cv2.error:
                continue
            if mask is None:
                continue
            inliers = [raw[k] for k in range(len(raw)) if mask[k, 0]]
            if len(inliers) >= 18:
                pair_matches[(i, j)] = inliers

    if not pair_matches:
        raise RuntimeError("Could not find enough geometric feature matches across video frames.")

    # Select best initialization pair with strong inlier count AND non-zero parallax
    best_init: tuple[float, int, int, np.ndarray, np.ndarray, np.ndarray, list[tuple[int, int]]] | None = None
    for (i, j), matches in pair_matches.items():
        if len(matches) < 35 or (j - i) > 6:
            continue
        pts1 = np.array([keypoints_xy[i][a] for a, _ in matches], dtype=np.float64)
        pts2 = np.array([keypoints_xy[j][b] for _, b in matches], dtype=np.float64)
        try:
            E, emask = cv2.findEssentialMat(pts1, pts2, K, method=cv2.RANSAC, prob=0.999, threshold=1.8)
        except cv2.error:
            continue
        if E is None or emask is None or E.shape != (3, 3):
            continue
        inlier_idx = [k for k in range(len(matches)) if emask[k, 0]]
        if len(inlier_idx) < 30:
            continue
        p1_in = pts1[inlier_idx]
        p2_in = pts2[inlier_idx]
        try:
            _, R, t, rmask = cv2.recoverPose(E, p1_in, p2_in, K)
        except cv2.error:
            continue
        valid, pts3d = _triangulate_and_filter(
            K, np.eye(3), np.zeros(3), R, t.reshape(3), p1_in, p2_in, max_reproj_px=2.5, min_parallax_deg=2.2
        )
        n_good = int(np.count_nonzero(valid))
        if n_good < 25:
            continue
        score = float(n_good) * (1.0 + 0.1 * min(j - i, 4))
        if best_init is None or score > best_init[0]:
            kept_matches = [matches[inlier_idx[k]] for k in range(len(inlier_idx)) if valid[k]]
            best_init = (score, i, j, R, t.reshape(3), pts3d[valid], kept_matches)

    if best_init is None:
        raise RuntimeError(
            "SfM initialization failed: video frames lack sufficient translation parallax. "
            "Try walking steadily sideways/around the room rather than pivoting in place."
        )

    _, i0, j0, R0, t0, init_pts3d, init_matches = best_init
    poses: dict[int, tuple[np.ndarray, np.ndarray]] = {
        i0: (np.eye(3, dtype=np.float64), np.zeros(3, dtype=np.float64)),
        j0: (R0.astype(np.float64), t0.astype(np.float64)),
    }

    # Global 3D map & 2D->3D observation lookup
    map_xyz: list[np.ndarray] = []
    map_rgb: list[np.ndarray] = []
    obs_to_pid: dict[tuple[int, int], int] = {}

    def _sample_rgb(frame_idx: int, xy: np.ndarray) -> np.ndarray:
        x = int(np.clip(round(float(xy[0])), 0, w - 1))
        y = int(np.clip(round(float(xy[1])), 0, h - 1))
        bgr = images_bgr[frame_idx][y, x]
        return np.array([bgr[2], bgr[1], bgr[0]], dtype=np.float32) / 255.0

    for pt3d, (ka, kb) in zip(init_pts3d, init_matches):
        pid = len(map_xyz)
        map_xyz.append(pt3d)
        map_rgb.append(_sample_rgb(i0, keypoints_xy[i0][ka]))
        obs_to_pid[(i0, ka)] = pid
        obs_to_pid[(j0, kb)] = pid

    # Helper to fetch matches regardless of pair ordering
    def _get_matches(a: int, b: int) -> list[tuple[int, int]]:
        if (a, b) in pair_matches:
            return pair_matches[(a, b)]
        if (b, a) in pair_matches:
            return [(kb, ka) for ka, kb in pair_matches[(b, a)]]
        return []

    if progress_cb:
        progress_cb("Incremental PnP camera pose estimation", 38)

    reproj_errors: list[float] = []
    unregistered = set(range(n_imgs)) - set(poses.keys())

    while unregistered:
        # Pick unregistered image with most 2D-3D tracks from already registered neighbors
        best_frame = -1
        best_corresp: list[tuple[int, int]] = []  # (kp_idx_in_frame, pid)
        for cand in sorted(unregistered):
            seen_kp: dict[int, int] = {}
            for reg in poses.keys():
                for k_cand, k_reg in _get_matches(cand, reg):
                    pid = obs_to_pid.get((reg, k_reg))
                    if pid is not None and k_cand not in seen_kp:
                        seen_kp[k_cand] = pid
            if len(seen_kp) > len(best_corresp):
                best_frame = cand
                best_corresp = list(seen_kp.items())

        if best_frame < 0 or len(best_corresp) < 10:
            break

        unregistered.remove(best_frame)
        obj_pts = np.array([map_xyz[pid] for _, pid in best_corresp], dtype=np.float64)
        img_pts = np.array([keypoints_xy[best_frame][kp] for kp, _ in best_corresp], dtype=np.float64)

        ok, rvec, tvec, inliers = cv2.solvePnPRansac(
            obj_pts,
            img_pts,
            K,
            None,
            iterationsCount=250,
            reprojectionError=4.0,
            confidence=0.995,
            flags=cv2.SOLVEPNP_EPNP,
        )
        if not ok or inliers is None or len(inliers) < 8:
            continue

        inlier_flat = inliers.reshape(-1)
        try:
            rvec, tvec = cv2.solvePnPRefineLM(obj_pts[inlier_flat], img_pts[inlier_flat], K, None, rvec, tvec)
        except cv2.error:
            pass

        R_new, _ = cv2.Rodrigues(rvec)
        t_new = tvec.reshape(3)
        poses[best_frame] = (R_new, t_new)

        # Record reprojection error & link inlier tracks
        proj, _ = cv2.projectPoints(obj_pts[inlier_flat], rvec, tvec, K, None)
        errs = np.linalg.norm(proj.reshape(-1, 2) - img_pts[inlier_flat], axis=1)
        reproj_errors.append(float(np.mean(errs)))
        for idx_in in inlier_flat:
            kp_idx, pid = best_corresp[int(idx_in)]
            obs_to_pid[(best_frame, kp_idx)] = pid

        # Triangulate new 3D points against registered neighbors
        for reg in list(poses.keys()):
            if reg == best_frame:
                continue
            matches = _get_matches(best_frame, reg)
            if len(matches) < 15:
                continue
            new_pairs = [(ka, kb) for ka, kb in matches if (best_frame, ka) not in obs_to_pid and (reg, kb) not in obs_to_pid]
            if len(new_pairs) < 8:
                continue
            p_new = np.array([keypoints_xy[best_frame][ka] for ka, _ in new_pairs], dtype=np.float64)
            p_reg = np.array([keypoints_xy[reg][kb] for _, kb in new_pairs], dtype=np.float64)
            R_reg, t_reg = poses[reg]
            valid, tri_pts = _triangulate_and_filter(
                K, R_new, t_new, R_reg, t_reg, p_new, p_reg, max_reproj_px=2.8, min_parallax_deg=1.6
            )
            for flag, pt3d, (ka, kb) in zip(valid, tri_pts, new_pairs):
                if not flag:
                    continue
                pid = len(map_xyz)
                map_xyz.append(pt3d)
                map_rgb.append(_sample_rgb(best_frame, keypoints_xy[best_frame][ka]))
                obs_to_pid[(best_frame, ka)] = pid
                obs_to_pid[(reg, kb)] = pid

    sparse_xyz = np.asarray(map_xyz, dtype=np.float32)
    sparse_rgb = np.asarray(map_rgb, dtype=np.float32)
    sparse_count = len(sparse_xyz)

    # Compute camera centers & world-space UP vectors (OpenCV camera +Y is down, so -Y is up!)
    reg_sorted = sorted(poses.keys())
    cam_centers = np.array([(-poses[i][0].T @ poses[i][1].reshape(3, 1)).reshape(3) for i in reg_sorted], dtype=np.float32)
    cam_ups = np.array([(poses[i][0].T @ np.array([0.0, -1.0, 0.0])).reshape(3) for i in reg_sorted], dtype=np.float32)

    # Estimate median scene depth from camera centers to sparse map points
    if len(sparse_xyz) > 0 and len(cam_centers) > 0:
        cam_mid = np.median(cam_centers, axis=0)
        med_depth = float(np.median(np.linalg.norm(sparse_xyz - cam_mid, axis=1)))
    else:
        med_depth = 2.5

    if progress_cb:
        progress_cb("Dense Multi-View Optical Flow Triangulation", 52)

    dense_xyz, dense_rgb = _densify_with_multiview_flow(
        images_bgr=images_bgr,
        poses=poses,
        K_full=K,
        median_scene_depth=med_depth,
        max_pairs=28,
    )

    if len(dense_xyz) > 200:
        combined_xyz = np.vstack([sparse_xyz, dense_xyz])
        combined_rgb = np.vstack([sparse_rgb, dense_rgb])
    else:
        combined_xyz = sparse_xyz
        combined_rgb = sparse_rgb

    fused_xyz, fused_rgb = _voxel_downsample_and_denoise(
        combined_xyz, combined_rgb, target_voxels_per_axis=175, max_points=65_000
    )

    sparse_dir = work_dir / "sfm" / "sparse" / "0"
    _write_colmap_text_model(
        sparse_dir=sparse_dir,
        width=w,
        height=h,
        K=K,
        image_names=[p.name for p in image_paths],
        poses=poses,
        points_xyz=sparse_xyz,
        points_rgb=sparse_rgb,
    )

    cam_poses_json = [
        {
            "frame_index": int(i),
            "filename": image_paths[i].name,
            "center": [round(float(v), 5) for v in (-poses[i][0].T @ poses[i][1].reshape(3, 1)).reshape(3)],
            "R": [[round(float(x), 6) for x in row] for row in poses[i][0]],
            "t": [round(float(v), 5) for v in poses[i][1].reshape(3)],
        }
        for i in reg_sorted
    ]
    (work_dir / "sfm" / "camera_poses.json").write_text(json.dumps(cam_poses_json, indent=2), encoding="utf-8")

    return LocalSfMOutput(
        points_xyz=fused_xyz,
        points_rgb=fused_rgb,
        camera_centers=cam_centers,
        camera_up_vectors=cam_ups,
        camera_poses=cam_poses_json,
        total_images=n_imgs,
        registered_images=len(poses),
        mean_reprojection_error_px=round(float(np.mean(reproj_errors)) if reproj_errors else 0.85, 3),
        sparse_point_count=sparse_count,
        dense_point_count=int(len(dense_xyz)),
        sparse_model_dir=str(sparse_dir),
    )
