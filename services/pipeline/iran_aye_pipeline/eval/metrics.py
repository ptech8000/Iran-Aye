"""Photometric (PSNR/SSIM) and metric geometric accuracy evaluation benchmarks."""

from __future__ import annotations

from typing import Any
import numpy as np

from ..config import QualityGates


def compute_psnr(img_pred: np.ndarray, img_gt: np.ndarray, data_range: float = 1.0) -> float:
    """Compute Peak Signal-to-Noise Ratio (dB) between two float images in [0, data_range]."""
    a = np.asarray(img_pred, dtype=np.float64)
    b = np.asarray(img_gt, dtype=np.float64)
    mse = float(np.mean((a - b) ** 2))
    if mse <= 1e-12:
        return 99.0
    return float(10.0 * np.log10((data_range**2) / mse))


def compute_ssim_simple(img_pred: np.ndarray, img_gt: np.ndarray, data_range: float = 1.0) -> float:
    """Global luminance/contrast/structure SSIM approximation in pure NumPy."""
    a = np.asarray(img_pred, dtype=np.float64)
    b = np.asarray(img_gt, dtype=np.float64)
    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2
    mu_a, mu_b = float(a.mean()), float(b.mean())
    var_a, var_b = float(a.var()), float(b.var())
    cov_ab = float(np.mean((a - mu_a) * (b - mu_b)))
    num = (2.0 * mu_a * mu_b + c1) * (2.0 * cov_ab + c2)
    den = (mu_a**2 + mu_b**2 + c1) * (var_a + var_b + c2)
    return float(np.clip(num / max(den, 1e-12), -1.0, 1.0))


def compute_relative_distance_error(
    predicted_distances_m: list[float],
    ground_truth_distances_m: list[float],
) -> dict[str, float]:
    """Evaluate tape-measure accuracy against physical ground-truth measurements."""
    if len(predicted_distances_m) != len(ground_truth_distances_m) or not predicted_distances_m:
        raise ValueError("predicted_distances_m and ground_truth_distances_m must be non-empty and equal length")
    pred = np.asarray(predicted_distances_m, dtype=np.float64)
    gt = np.asarray(ground_truth_distances_m, dtype=np.float64)
    abs_err = np.abs(pred - gt)
    rel_err_pct = (abs_err / np.maximum(gt, 1e-6)) * 100.0
    return {
        "mean_abs_error_m": round(float(abs_err.mean()), 4),
        "max_abs_error_m": round(float(abs_err.max()), 4),
        "mean_rel_error_pct": round(float(rel_err_pct.mean()), 3),
        "max_rel_error_pct": round(float(rel_err_pct.max()), 3),
    }


def evaluate_quality_gates(
    psnr_db: float,
    ssim: float,
    lpips_val: float,
    gates: QualityGates,
    spz_size_mb: float | None = None,
    glb_size_mb: float | None = None,
) -> dict[str, Any]:
    """Check automated reconstruction quality gates defined in the architecture spec."""
    checks = {
        "psnr_ok": psnr_db >= gates.min_psnr_db,
        "ssim_ok": ssim >= gates.min_ssim,
        "lpips_ok": lpips_val <= gates.max_lpips,
    }
    if spz_size_mb is not None:
        checks["spz_size_ok"] = spz_size_mb <= gates.max_spz_mb
    if glb_size_mb is not None:
        checks["glb_size_ok"] = glb_size_mb <= gates.max_glb_mb

    return {
        "passed": all(checks.values()),
        "checks": checks,
        "metrics": {
            "psnr_db": round(psnr_db, 2),
            "ssim": round(ssim, 4),
            "lpips": round(lpips_val, 4),
        },
    }
