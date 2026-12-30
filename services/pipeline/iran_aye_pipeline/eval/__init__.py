"""Evaluation and quality-gate benchmark harness."""

from .metrics import compute_psnr, compute_relative_distance_error, compute_ssim_simple, evaluate_quality_gates

__all__ = [
    "compute_psnr",
    "compute_ssim_simple",
    "compute_relative_distance_error",
    "evaluate_quality_gates",
]
