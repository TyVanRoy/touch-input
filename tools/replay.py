"""Replay a recording through the live pipeline, with no camera attached.

This is the development loop: record once at the wall, then iterate on thresholds and
detection logic against identical frames until the behaviour is right.

    python tools/replay.py five-fingers
    python tools/replay.py empty-wall --ui combined
    python tools/replay.py empty-wall --headless      # count detections, no window
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from touchwall.calibration.plane import build_surface_model, median_depth  # noqa: E402
from touchwall.capture import MockCamera  # noqa: E402
from touchwall.config import RECORDINGS_DIR, Config  # noqa: E402
from touchwall.detection import detect  # noqa: E402
from touchwall.main import run  # noqa: E402


def resolve(name: str) -> Path:
    path = Path(name)
    if path.exists():
        return path
    candidate = RECORDINGS_DIR / name
    if candidate.exists():
        return candidate
    available = sorted(p.name for p in RECORDINGS_DIR.glob("*") if (p / "meta.json").exists())
    raise SystemExit(
        f"no recording '{name}'.\n"
        f"available: {', '.join(available) if available else '(none yet)'}\n"
        f"record one with: python tools/record_frames.py {name}"
    )


def headless(recording: Path, config: Config) -> int:
    """Run detection over every frame and report, without opening a window.

    Calibrates the plane from the first N frames of the recording itself, which is right
    for an empty-wall clip and approximately right for the others (a hand present during
    those frames is rejected by RANSAC as an outlier).
    """
    camera = MockCamera(recording, loop=False, realtime=False)
    frames = [f.depth_mm for f in camera.frames()]

    n_calib = min(config.surface.calib_frames, len(frames))
    surface = build_surface_model(
        median_depth(frames[:n_calib]), camera.intrinsics, config.surface
    )
    ok, summary = surface.is_healthy(config.surface.min_coverage)
    print(f"surface: {summary}")

    counts: list[int] = []
    for depth in frames:
        counts.append(len(detect(depth, surface, config.touch).touches))

    total = sum(counts)
    frames_with = sum(1 for c in counts if c > 0)
    print(f"frames:  {len(frames)}")
    print(f"touches: {total} total, {frames_with} frames with at least one")
    if counts:
        print(f"         max {max(counts)} simultaneous, mean {total / len(counts):.2f}/frame")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", help="recording name or path")
    parser.add_argument("--config", default=None)
    parser.add_argument("--ui", default=None, choices=["controller", "projector", "combined"])
    parser.add_argument("--headless", action="store_true", help="no window; print a summary")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)-7s %(message)s")
    config = Config.load(args.config)
    recording = resolve(args.recording)

    if args.headless:
        return headless(recording, config)
    return run(config, str(recording), args.ui)


if __name__ == "__main__":
    sys.exit(main())
