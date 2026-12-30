"""Command-line interface (`iran-aye-run`) for the Ìran-Àyè CV pipeline."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .config import PipelineConfig
from .demo_generator import generate_demo_room
from .runner import run_pipeline


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="iran-aye-run",
        description="Ìran-Àyè — Monocular phone video to photorealistic 3DGS + metric .glb + 2D floorplan",
    )
    parser.add_argument("--video", type=Path, help="Input phone video (.mp4 / .mov)")
    parser.add_argument("--output", type=Path, required=True, help="Output directory for artifacts")
    parser.add_argument("--profile", choices=["fast", "production"], default="fast", help="Hardware compute profile")
    parser.add_argument("--demo", action="store_true", help="Generate deterministic metric demo room on CPU")
    args = parser.parse_args(argv)

    if args.demo:
        res = generate_demo_room(args.output)
        print(json.dumps(res.to_dict(), indent=2))
        return 0

    if not args.video:
        parser.error("Provide --video <path> or --demo")

    def _log(stage: str, status: str, pct: int, metrics: dict | None) -> None:
        print(f"[{pct:3d}%] {stage} ({status}) {metrics or ''}")

    cfg = PipelineConfig.from_profile(args.profile)
    res = run_pipeline(args.video, args.output, config=cfg, progress_callback=_log)
    print(json.dumps(res.to_dict(), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
