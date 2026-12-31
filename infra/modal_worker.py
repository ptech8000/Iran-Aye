"""Modal.com Serverless GPU Worker for Ìran-Àyè.

Deploy with:
    pip install modal
    modal setup
    modal deploy infra/modal_worker.py

Then configure `GPU_WEBHOOK_URL` in `apps/api/.env` with the printed web endpoint URL.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Any

import modal

app = modal.App("iran-aye-gpu-worker")

gpu_image = (
    modal.Image.from_registry(
        "nvidia/cuda:12.4.1-cudnn-devel-ubuntu22.04",
        add_python="3.11",
    )
    .apt_install("git", "ffmpeg", "libgl1", "libglib2.0-0", "libgomp1", "cmake", "ninja-build")
    .pip_install(
        "torch==2.4.1",
        "torchvision==0.19.1",
        extra_index_url="https://download.pytorch.org/whl/cu124",
    )
    .pip_install(
        "pycolmap",
        "gsplat>=1.4.0",
        "open3d>=0.18.0",
        "transformers>=4.44",
        "timm>=1.0",
        "pillow",
        "trimesh",
        "shapely",
        "opencv-python-headless",
        "scipy",
        "scikit-image",
        "httpx",
        "pydantic>=2.6",
        "fastapi[standard]",
    )
    .run_commands("pip install --no-deps git+https://github.com/cvg/LightGlue.git")
    .add_local_dir("services/pipeline", remote_path="/workspace/services/pipeline")
)

weights_volume = modal.Volume.from_name("iran-aye-model-cache", create_if_missing=True)


@app.function(
    image=gpu_image,
    gpu="L40S",
    timeout=1800,
    volumes={"/cache/models": weights_volume},
)
def run_reconstruction_job(
    scan_id: str,
    video_url: str,
    callback_url: str,
    profile: str = "production",
    api_token: str | None = None,
) -> dict[str, Any]:
    """Download phone video, execute the 5-stage pipeline on GPU, and report artifacts."""
    import sys

    sys.path.insert(0, "/workspace/services/pipeline")
    import httpx
    from iran_aye_pipeline.config import PipelineConfig
    from iran_aye_pipeline.runner import run_pipeline

    os.environ.setdefault("TORCH_HOME", "/cache/models/torch")
    os.environ.setdefault("HF_HOME", "/cache/models/hf")

    headers = {"Authorization": f"Bearer {api_token}"} if api_token else {}

    def report_stage(stage: str, status: str, progress: int, metrics: dict[str, Any] | None = None) -> None:
        if not callback_url:
            return
        try:
            httpx.post(
                callback_url,
                json={
                    "scan_id": scan_id,
                    "stage": stage,
                    "status": status,
                    "progress_pct": progress,
                    "metrics": metrics or {},
                },
                headers=headers,
                timeout=30.0,
            )
        except Exception as exc:
            print(f"[modal] Callback warning ({stage}): {exc}")

    with tempfile.TemporaryDirectory(prefix=f"iran_aye_{scan_id}_") as tmp_dir:
        tmp = Path(tmp_dir)
        video_path = tmp / "input.mp4"
        output_dir = tmp / "output"

        report_stage("download", "extracting", 5, {"source": video_url})
        with httpx.stream("GET", video_url, headers=headers, timeout=180.0, follow_redirects=True) as resp:
            resp.raise_for_status()
            with open(video_path, "wb") as f:
                for chunk in resp.iter_bytes(chunk_size=1024 * 1024):
                    f.write(chunk)

        cfg = PipelineConfig.from_profile(profile)
        result = run_pipeline(
            video_path=video_path,
            output_dir=output_dir,
            config=cfg,
            progress_callback=report_stage,
        )

        # Upload generated artifacts back to FastAPI storage endpoint if callback is configured
        artifacts_endpoint = callback_url.replace("/stage-update", "/artifacts")
        files_to_upload = [
            ("splat", output_dir / "scene.spz"),
            ("splat_ply", output_dir / "scene.ply"),
            ("mesh", output_dir / "collision.glb"),
            ("floorplan_svg", output_dir / "floorplan.svg"),
            ("floorplan_json", output_dir / "floorplan.json"),
            ("manifest", output_dir / "scene_manifest.json"),
        ]
        uploaded: dict[str, str] = {}
        for key, path in files_to_upload:
            if path.exists():
                with open(path, "rb") as fh:
                    resp = httpx.post(
                        artifacts_endpoint,
                        data={"artifact_type": key},
                        files={"file": (path.name, fh, "application/octet-stream")},
                        headers=headers,
                        timeout=180.0,
                    )
                    if resp.is_success:
                        uploaded[key] = resp.json().get("url", "")

        report_stage("complete", "ready", 100, {"uploaded": uploaded, "summary": result.to_dict()})
        return result.to_dict()


@app.function(image=gpu_image)
@modal.fastapi_endpoint(method="POST")
def trigger_scan(payload: dict[str, Any]) -> dict[str, Any]:
    """HTTP webhook called by FastAPI when a user uploads a new room video."""
    call = run_reconstruction_job.spawn(
        scan_id=payload["scan_id"],
        video_url=payload["video_url"],
        callback_url=payload.get("callback_url", ""),
        profile=payload.get("profile", "production"),
        api_token=payload.get("api_token"),
    )
    return {"accepted": True, "modal_call_id": call.object_id, "scan_id": payload["scan_id"]}
