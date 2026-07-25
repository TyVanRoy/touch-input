"""Generate a synthetic recording, so the pipeline can be exercised with no camera.

Real recordings off a real wall are what the thresholds must ultimately be tuned
against; this exists so that the plumbing -- mock camera, calibration, detection, UI --
can be smoke-tested and regression-tested anywhere, including CI.

    python tools/make_synthetic_recording.py synthetic-touches --seconds 6
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from touchwall.calibration.plane import plane_to_depth_map  # noqa: E402
from touchwall.config import RECORDINGS_DIR  # noqa: E402
from touchwall.types import Intrinsics  # noqa: E402

DEPTH_SCALE = 0.001  # 1mm per unit, matching a D400 default


def generate(
    name: str,
    seconds: float,
    fps: int,
    width: int,
    height: int,
    n_fingers: int,
    noise_mm: float,
    overwrite: bool,
) -> int:
    out_dir = RECORDINGS_DIR / name
    if out_dir.exists():
        if not overwrite:
            print(f"{out_dir} exists. Pass --overwrite.")
            return 1
        shutil.rmtree(out_dir)
    frames_dir = out_dir / "frames"
    frames_dir.mkdir(parents=True)

    intr = Intrinsics(width, height, 420.0, 420.0, width / 2, height / 2)

    # A wall about 2m away, viewed obliquely -- the situation the pipeline is built for.
    normal = np.array([0.35, -0.15, -0.92])
    normal /= np.linalg.norm(normal)
    d_surf, _ = plane_to_depth_map(normal, 2000.0, intr)

    rng = np.random.default_rng(42)
    n_frames = int(seconds * fps)
    yy, xx = np.mgrid[0:height, 0:width]

    for i in range(n_frames):
        depth = d_surf + rng.normal(0, noise_mm, d_surf.shape).astype(np.float32)

        # Fingers press for the middle half of the clip, so the same recording exercises
        # both the empty-surface case and the contact case.
        t = i / max(n_frames - 1, 1)
        if 0.25 < t < 0.75 and n_fingers:
            phase = (t - 0.25) / 0.5
            for f in range(n_fingers):
                cx = int(width * (0.25 + 0.12 * f) + 60 * np.sin(phase * 2 * np.pi + f))
                cy = int(height * 0.45 + 40 * np.cos(phase * 2 * np.pi + f * 0.7))
                # ~15mm proud of the surface: solidly inside the default 8-35mm band.
                depth[(xx - cx) ** 2 + (yy - cy) ** 2 <= 9**2] -= 15.0

        raw = np.clip(depth / (DEPTH_SCALE * 1000.0), 0, 65535).astype(np.uint16)
        np.save(frames_dir / f"{i:06d}.npy", raw)

    meta = {
        "name": name,
        "recorded_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "synthetic": True,
        "frames": n_frames,
        "seconds": seconds,
        "fps": fps,
        "depth_scale": DEPTH_SCALE,
        "intrinsics": intr.to_dict(),
        "notes": f"{n_fingers} fingers at 15mm, gaussian noise sd {noise_mm}mm",
    }
    with open(out_dir / "meta.json", "w", encoding="utf-8") as handle:
        json.dump(meta, handle, indent=2)

    print(f"wrote {n_frames} synthetic frames to {out_dir}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", nargs="?", default="synthetic-touches")
    parser.add_argument("--seconds", type=float, default=6.0)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--width", type=int, default=848)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--fingers", type=int, default=5)
    parser.add_argument("--noise-mm", type=float, default=2.0)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    return generate(
        args.name, args.seconds, args.fps, args.width, args.height,
        args.fingers, args.noise_mm, args.overwrite,
    )


if __name__ == "__main__":
    sys.exit(main())
