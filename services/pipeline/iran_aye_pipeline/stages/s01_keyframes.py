"""Stage 1 — Intelligent Video Ingestion, Blur Rejection & Optical Flow Keyframing."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import numpy as np

from ..config import KeyframeConfig
from ..schemas import KeyframeInfo, KeyframeStageResult


def compute_laplacian_sharpness(gray: np.ndarray) -> float:
    """Compute Variance of Laplacian sharpness score (higher = sharper)."""
    arr = np.asarray(gray, dtype=np.float32)
    if arr.ndim == 3:
        arr = arr.mean(axis=2)
    if arr.shape[0] < 3 or arr.shape[1] < 3:
        return 0.0

    try:
        import cv2

        return float(cv2.Laplacian(arr, cv2.CV_32F).var())
    except ImportError:
        lap = (
            arr[:-2, 1:-1]
            + arr[2:, 1:-1]
            + arr[1:-1, :-2]
            + arr[1:-1, 2:]
            - 4.0 * arr[1:-1, 1:-1]
        )
        return float(np.var(lap))


def estimate_optical_flow_magnitude(prev_gray: np.ndarray, next_gray: np.ndarray) -> float:
    """Estimate median pixel translation magnitude between two frames.

    Uses Shi-Tomasi corners + Lucas-Kanade pyramidal optical flow when OpenCV is
    available, with a pure-NumPy 2D FFT phase-correlation fallback.
    """
    a = np.asarray(prev_gray, dtype=np.float32)
    b = np.asarray(next_gray, dtype=np.float32)
    if a.shape != b.shape or a.size == 0:
        return 0.0

    try:
        import cv2

        a_u8 = np.clip(a, 0, 255).astype(np.uint8)
        b_u8 = np.clip(b, 0, 255).astype(np.uint8)
        pts = cv2.goodFeaturesToTrack(a_u8, maxCorners=200, qualityLevel=0.01, minDistance=12)
        if pts is None or len(pts) < 8:
            return 0.0
        nxt, status, _ = cv2.calcOpticalFlowPyrLK(a_u8, b_u8, pts, None)
        if nxt is None or status is None:
            return 0.0
        valid = status.reshape(-1) == 1
        if not np.any(valid):
            return 0.0
        disp = np.linalg.norm((nxt[valid] - pts[valid]).reshape(-1, 2), axis=1)
        return float(np.median(disp))
    except ImportError:
        # Pure-NumPy phase correlation shift estimate
        fa = np.fft.fft2(a - a.mean())
        fb = np.fft.fft2(b - b.mean())
        cross = fa * np.conj(fb)
        denom = np.abs(cross) + 1e-8
        corr = np.fft.ifft2(cross / denom).real
        peak = np.unravel_index(np.argmax(corr), corr.shape)
        dy = peak[0] if peak[0] <= a.shape[0] // 2 else peak[0] - a.shape[0]
        dx = peak[1] if peak[1] <= a.shape[1] // 2 else peak[1] - a.shape[1]
        return float(np.hypot(dx, dy))


def select_keyframes_from_scores(
    sharpness_scores: list[float],
    flow_magnitudes: list[float],
    timestamps: list[float],
    cfg: KeyframeConfig,
) -> list[KeyframeInfo]:
    """Partition frames into temporal windows, pick sharpest frame with enough parallax,
    and assign a uniform 10% validation holdout split."""
    n = len(sharpness_scores)
    if n == 0:
        return []

    target = min(cfg.target_frames, n)
    window_size = max(1, n // target)
    selected_indices: list[int] = []
    accum_flow = cfg.min_optical_flow_px  # always allow first good frame
    median_sharp = float(np.median(sharpness_scores))
    adaptive_min_sharp = min(cfg.min_laplacian_var, max(8.0, 0.25 * median_sharp))
    skipped_in_a_row = 0

    for start in range(0, n, window_size):
        end = min(n, start + window_size)
        window_idxs = list(range(start, end))
        best_idx = max(window_idxs, key=lambda idx: sharpness_scores[idx])
        window_flow = sum(flow_magnitudes[i] for i in window_idxs)
        accum_flow += window_flow

        # Never drop more than 1 consecutive window so SfM maintains continuous visual overlap
        if sharpness_scores[best_idx] < adaptive_min_sharp and selected_indices and skipped_in_a_row < 1:
            skipped_in_a_row += 1
            continue
        if accum_flow < cfg.min_optical_flow_px and selected_indices and skipped_in_a_row < 2:
            skipped_in_a_row += 1
            continue

        selected_indices.append(best_idx)
        accum_flow = 0.0
        skipped_in_a_row = 0
        if len(selected_indices) >= target:
            break

    if not selected_indices:
        selected_indices = [int(np.argmax(sharpness_scores))]

    # Uniformly spaced held-out validation split (~10%)
    val_stride = max(2, round(1.0 / cfg.val_split_ratio)) if cfg.val_split_ratio > 0 else 0
    results: list[KeyframeInfo] = []
    for k, frame_idx in enumerate(selected_indices):
        is_val = val_stride > 0 and (k % val_stride == val_stride - 1)
        results.append(
            KeyframeInfo(
                index=frame_idx,
                timestamp_sec=round(float(timestamps[frame_idx]), 3),
                filename=f"frame_{k:04d}.jpg",
                sharpness_laplacian=round(float(sharpness_scores[frame_idx]), 2),
                optical_flow_px=round(float(flow_magnitudes[frame_idx]), 2),
                split="val" if is_val else "train",
            )
        )
    return results


def probe_video_metadata(video_path: Path) -> dict[str, Any]:
    """Read basic video container metadata via ffprobe when available."""
    try:
        out = subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=width,height,r_frame_rate,duration",
                "-of",
                "json",
                str(video_path),
            ],
            stderr=subprocess.DEVNULL,
            text=True,
        )
        data = json.loads(out)
        stream = data["streams"][0]
        num, den = (int(x) for x in stream.get("r_frame_rate", "30/1").split("/"))
        fps = num / max(den, 1)
        return {
            "width": int(stream.get("width", 1920)),
            "height": int(stream.get("height", 1080)),
            "fps": float(fps),
            "duration_sec": float(stream.get("duration", 0.0)),
        }
    except Exception:
        return {"width": 0, "height": 0, "fps": 30.0, "duration_sec": 0.0}


def run_stage_01_keyframes(
    video_path: Path,
    work_dir: Path,
    cfg: KeyframeConfig,
) -> KeyframeStageResult:
    """Decode a handheld phone video and export sharp, parallax-rich keyframes."""
    try:
        import cv2
    except ImportError as exc:
        raise RuntimeError(
            "OpenCV (`opencv-python-headless`) is required for Stage 1 video decoding. "
            "Install `pip install -e services/pipeline[cv]` or run `--demo` on CPU."
        ) from exc

    images_dir = work_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video file: {video_path}")

    meta = probe_video_metadata(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or meta["fps"] or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or meta["width"])
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or meta["height"])
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    duration = (total_frames / fps) if (total_frames and fps) else meta["duration_sec"]

    # Sample at up to ~6 Hz during analysis pass to keep memory and runtime fast
    sample_stride = max(1, int(round(fps / 6.0)))
    sampled_frames: list[np.ndarray] = []
    sharpness_scores: list[float] = []
    flow_scores: list[float] = []
    timestamps: list[float] = []
    prev_small: np.ndarray | None = None

    idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if idx % sample_stride == 0:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            small = cv2.resize(gray, (320, max(180, int(320 * gray.shape[0] / max(gray.shape[1], 1)))))
            sharpness = compute_laplacian_sharpness(small)
            flow = estimate_optical_flow_magnitude(prev_small, small) if prev_small is not None else 0.0
            prev_small = small

            sampled_frames.append(frame)
            sharpness_scores.append(sharpness)
            flow_scores.append(flow)
            timestamps.append(idx / fps)
        idx += 1
    cap.release()

    selected = select_keyframes_from_scores(sharpness_scores, flow_scores, timestamps, cfg)

    # Save resized keyframes (<= max_long_edge)
    for kf in selected:
        frame = sampled_frames[kf.index]
        h, w = frame.shape[:2]
        long_edge = max(h, w)
        if long_edge > cfg.max_long_edge:
            scale = cfg.max_long_edge / long_edge
            frame = cv2.resize(frame, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(images_dir / kf.filename), frame, [int(cv2.IMWRITE_JPEG_QUALITY), 95])

    train_count = sum(1 for k in selected if k.split == "train")
    val_count = len(selected) - train_count

    result = KeyframeStageResult(
        source_fps=round(float(fps), 2),
        source_resolution=(width, height),
        duration_sec=round(float(duration), 2),
        total_decoded_frames=idx,
        selected_keyframes=selected,
        train_count=train_count,
        val_count=val_count,
    )
    (work_dir / "keyframes_manifest.json").write_text(result.model_dump_json(indent=2), encoding="utf-8")
    return result
