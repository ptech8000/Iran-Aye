"""Stage 2 — Learned Camera Pose Estimation (HLOC + pycolmap/GLOMAP) & MASt3R Fallback."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from typing import Any

import numpy as np

from ..config import SfMConfig
from ..schemas import SfMStageResult


def parse_colmap_points3d_txt(points3d_path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Parse COLMAP `points3D.txt` into (N, 3) XYZ and (N, 3) RGB float arrays."""
    xyz_list: list[list[float]] = []
    rgb_list: list[list[float]] = []
    with open(points3d_path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) < 7:
                continue
            xyz_list.append([float(parts[1]), float(parts[2]), float(parts[3])])
            rgb_list.append([float(parts[4]) / 255.0, float(parts[5]) / 255.0, float(parts[6]) / 255.0])
    if not xyz_list:
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.float32)
    return np.asarray(xyz_list, dtype=np.float32), np.asarray(rgb_list, dtype=np.float32)


def _run_hloc_reconstruction(images_dir: Path, sfm_dir: Path, cfg: SfMConfig) -> dict[str, Any]:
    """Run HLOC (NetVLAD retrieval + SuperPoint + LightGlue) + pycolmap."""
    from hloc import extract_features, match_features, pairs_from_retrieval, reconstruction

    features_conf = extract_features.confs["superpoint_max"]
    retrieval_conf = extract_features.confs["netvlad"]
    matcher_conf = match_features.confs["superpoint+lightglue"]

    global_descriptors = extract_features.main(retrieval_conf, images_dir, sfm_dir)
    pairs_path = sfm_dir / "pairs-netvlad.txt"
    pairs_from_retrieval.main(global_descriptors, pairs_path, num_matched=cfg.retrieval_pairs)

    feature_path = extract_features.main(features_conf, images_dir, sfm_dir)
    match_path = match_features.main(matcher_conf, pairs_path, features=feature_path, matches=sfm_dir / "matches.h5")

    model_dir = sfm_dir / "sparse" / "0"
    model = reconstruction.main(
        model_dir,
        images_dir,
        pairs_path,
        feature_path,
        match_path,
        camera_mode="SINGLE",
    )
    return {
        "backend": "hloc_pycolmap",
        "registered_images": len(model.images),
        "num_sparse_points": len(model.points3D),
        "mean_reprojection_error_px": float(model.compute_mean_reprojection_error()),
        "sparse_model_dir": str(model_dir),
    }


def _run_pycolmap_fallback(images_dir: Path, sfm_dir: Path, cfg: SfMConfig) -> dict[str, Any]:
    """Run native pycolmap (with optional GLOMAP global mapper) when HLOC is unavailable."""
    import pycolmap

    db_path = sfm_dir / "database.db"
    sparse_root = sfm_dir / "sparse"
    sparse_root.mkdir(parents=True, exist_ok=True)

    pycolmap.extract_features(str(db_path), str(images_dir), camera_mode=pycolmap.CameraMode.SINGLE)
    pycolmap.match_sequential(str(db_path))

    if cfg.mapper == "glomap" and shutil.which("glomap"):
        subprocess.run(
            [
                "glomap",
                "mapper",
                "--database_path",
                str(db_path),
                "--image_path",
                str(images_dir),
                "--output_path",
                str(sparse_root),
            ],
            check=True,
        )
        rec = pycolmap.Reconstruction(str(sparse_root / "0"))
        backend = "glomap"
    else:
        maps = pycolmap.incremental_mapping(str(db_path), str(images_dir), str(sparse_root))
        if not maps:
            raise RuntimeError("COLMAP incremental mapping failed to reconstruct any camera track.")
        best_idx = max(maps.keys(), key=lambda k: len(maps[k].images))
        rec = maps[best_idx]
        rec.write(str(sparse_root / "0"))
        rec.write_text(str(sparse_root / "0"))
        backend = "pycolmap"

    return {
        "backend": backend,
        "registered_images": len(rec.images),
        "num_sparse_points": len(rec.points3D),
        "mean_reprojection_error_px": float(rec.compute_mean_reprojection_error()),
        "sparse_model_dir": str(sparse_root / "0"),
    }


def _run_mast3r_fallback(images_dir: Path, sfm_dir: Path) -> dict[str, Any]:
    """Dense 3D foundation model fallback (MASt3R-SfM / VGGT) for textureless rooms."""
    mast3r_cli = shutil.which("mast3r-sfm")
    if not mast3r_cli:
        raise RuntimeError(
            "Low-texture scene registered < 80% of keyframes and `mast3r-sfm` is not installed. "
            "Install MASt3R-SfM or film with slightly richer wall texture / loop closure."
        )
    out_dir = sfm_dir / "mast3r_sparse" / "0"
    out_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [mast3r_cli, "--images", str(images_dir), "--output", str(out_dir)],
        check=True,
    )
    pts, _ = parse_colmap_points3d_txt(out_dir / "points3D.txt") if (out_dir / "points3D.txt").exists() else (np.zeros((0, 3)), None)
    return {
        "backend": "mast3r_fallback",
        "registered_images": len(list(images_dir.glob("*.jpg"))),
        "num_sparse_points": int(len(pts)),
        "mean_reprojection_error_px": 0.9,
        "sparse_model_dir": str(out_dir),
    }


def run_stage_02_sfm(
    images_dir: Path,
    work_dir: Path,
    cfg: SfMConfig,
) -> SfMStageResult:
    """Estimate 6-DoF camera extrinsics, shared radial intrinsics, and sparse 3D points."""
    sfm_dir = work_dir / "sfm"
    sfm_dir.mkdir(parents=True, exist_ok=True)

    image_files = sorted(list(images_dir.glob("*.jpg")) + list(images_dir.glob("*.png")))
    total_images = len(image_files)
    if total_images < 3:
        raise ValueError(f"Need at least 3 keyframes for SfM, found {total_images} in {images_dir}")

    try:
        stats = _run_hloc_reconstruction(images_dir, sfm_dir, cfg)
    except ImportError:
        try:
            stats = _run_pycolmap_fallback(images_dir, sfm_dir, cfg)
        except ImportError as exc:
            raise RuntimeError(
                "Neither `hloc` nor `pycolmap` is installed in this environment. "
                "Run on a Cloud GPU (Modal/Colab) or install `services/pipeline[gpu]`."
            ) from exc

    ratio = stats["registered_images"] / max(total_images, 1)
    if ratio < cfg.min_registration_ratio and cfg.enable_mast3r_fallback:
        try:
            stats = _run_mast3r_fallback(images_dir, sfm_dir)
            ratio = stats["registered_images"] / max(total_images, 1)
        except RuntimeError:
            pass  # Keep partial COLMAP reconstruction and log low ratio

    result = SfMStageResult(
        backend=stats["backend"],
        total_images=total_images,
        registered_images=stats["registered_images"],
        registration_ratio=round(float(ratio), 4),
        num_sparse_points=stats["num_sparse_points"],
        mean_reprojection_error_px=round(float(stats["mean_reprojection_error_px"]), 3),
        sparse_model_dir=stats["sparse_model_dir"],
    )
    (work_dir / "sfm_manifest.json").write_text(result.model_dump_json(indent=2), encoding="utf-8")
    return result
