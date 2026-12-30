"""Application configuration loaded from environment variables."""

from __future__ import annotations

import os
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[3]


class Settings:
    database_url: str = os.getenv("DATABASE_URL", f"sqlite:///{(ROOT_DIR / 'storage' / 'iran_aye.db').as_posix()}")
    storage_dir: Path = Path(os.getenv("LOCAL_STORAGE_DIR", str(ROOT_DIR / "storage"))).resolve()
    gpu_webhook_url: str = os.getenv("GPU_WEBHOOK_URL", "").strip()
    gpu_api_token: str = os.getenv("GPU_API_TOKEN", "").strip()
    api_callback_base_url: str = os.getenv("API_CALLBACK_BASE_URL", "http://localhost:8000").rstrip("/")
    cors_origins: list[str] = [
        origin.strip()
        for origin in os.getenv(
            "CORS_ORIGINS",
            "http://localhost:5173,http://127.0.0.1:5173,http://localhost:3000",
        ).split(",")
        if origin.strip()
    ]


settings = Settings()
settings.storage_dir.mkdir(parents=True, exist_ok=True)
