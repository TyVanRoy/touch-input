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

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from touchwall.calibration.plane import plane_to_depth_map  # noqa: E402
from touchwall.config import RECORDINGS_DIR  # noqa: E402
from touchwall.types import Intrinsics  # noqa: E402

DEPTH_SCALE = 0.001  # 1mm per unit, matching a D400 default


BASELINE_M = 0.095      # D455-class
SUBPIXEL_ERR_PX = 0.08


def tilt_for_range_ratio(intr: Intrinsics, near_mm: float, far_mm: float) -> np.ndarray:
    """Find a plane normal giving the requested near:far range spread across the frame.

    Beats hardcoding a normal and hoping: the addendum's error budget is quoted for a
    ~1.0-2.8m spread, and the synthetic scene should match the rig it stands in for.
    """
    target = far_mm / near_mm

    def ratio(tilt: float) -> float:
        normal = np.array([tilt, -tilt * 0.4, -1.0])
        normal /= np.linalg.norm(normal)
        d_surf, valid = plane_to_depth_map(normal, 1000.0, intr)
        return float(d_surf[valid].max() / d_surf[valid].min())

    low, high = 0.0, 1.2
    for _ in range(40):  # bisection; ratio is monotonic in tilt
        mid = (low + high) / 2
        if ratio(mid) < target:
            low = mid
        else:
            high = mid

    normal = np.array([high, -high * 0.4, -1.0])
    return normal / np.linalg.norm(normal)


def correlated_noise(shape, sigma_field, rng, correlation_px: float) -> np.ndarray:
    """Noise with a spatial correlation length, scaled to `sigma_field` per pixel.

    Independent per-pixel noise is the wrong model and makes the whole corpus too kind:
    the 3x3 morphological open in detection annihilates it, because an isolated hot pixel
    needs its entire neighbourhood hot to survive erosion. Real stereo noise is
    correlated -- matching operates on image patches, so neighbouring pixels err together
    and produce blob-shaped errors that survive opening and become ghost touches.

    Blurring white noise reduces its variance, so renormalize afterwards or the requested
    sigma is silently not the sigma you get.
    """
    white = rng.normal(0.0, 1.0, shape).astype(np.float32)
    if correlation_px <= 0:
        return white * sigma_field

    smoothed = cv2.GaussianBlur(white, (0, 0), correlation_px)
    smoothed /= smoothed.std()  # restore unit variance lost to blurring
    return smoothed * sigma_field


def stereo_noise_mm(d_surf: np.ndarray, fx: float, temporal_gain: float) -> np.ndarray:
    """Per-pixel depth noise from the same model detection uses.

    Flat gaussian noise across the frame is the wrong shape and quietly invalidates any
    experiment about range: real stereo error grows as z^2, so the far corners of a wall
    are several times noisier than the near edge. A synthetic clip with uniform noise
    will happily 'validate' a threshold that fails on real hardware.

    `temporal_gain` matters because recordings are written *after* the SDK filter chain
    (see tools/record_frames.py), so a synthetic clip must contain post-filter noise. Emit
    the raw figure and the corpus is roughly twice as noisy as anything the real pipeline
    will ever see, which is its own kind of wrong.
    """
    z_m = d_surf / 1000.0
    raw = (z_m**2) * SUBPIXEL_ERR_PX / (fx * BASELINE_M) * 1000.0
    return raw * temporal_gain


def generate(
    name: str,
    seconds: float,
    fps: int,
    width: int,
    height: int,
    n_fingers: int,
    noise_mm: float,
    overwrite: bool,
    near_mm: float = 1000.0,
    far_mm: float = 2800.0,
    press_mm: float = 18.0,
    range_noise: bool = True,
    correlation_px: float = 1.5,
    temporal_gain: float = 0.5,
) -> int:
    out_dir = RECORDINGS_DIR / name
    if out_dir.exists():
        if not overwrite:
            print(f"{out_dir} exists. Pass --overwrite.")
            return 1
        shutil.rmtree(out_dir)
    frames_dir = out_dir / "frames"
    frames_dir.mkdir(parents=True)

    intr = Intrinsics(width, height, 420.0, 420.0, width / 2, height / 2, baseline_m=BASELINE_M)

    # A wall viewed obliquely from one edge, spanning the requested range -- the geometry
    # the error budget in the addendum is quoted for.
    normal = tilt_for_range_ratio(intr, near_mm, far_mm)
    unit, _ = plane_to_depth_map(normal, 1000.0, intr)
    d_surf, _ = plane_to_depth_map(normal, 1000.0 * near_mm / unit.min(), intr)

    # Noise that grows with range, matching the physics, unless explicitly flattened.
    sigma = (
        stereo_noise_mm(d_surf, intr.fx, temporal_gain)
        if range_noise
        else np.full_like(d_surf, noise_mm)
    )
    print(
        f"wall {d_surf.min():.0f}-{d_surf.max():.0f}mm, "
        f"noise sd {sigma.min():.1f}-{sigma.max():.1f}mm, press {press_mm:.0f}mm"
    )

    rng = np.random.default_rng(42)
    n_frames = int(seconds * fps)
    yy, xx = np.mgrid[0:height, 0:width]

    for i in range(n_frames):
        depth = d_surf + correlated_noise(d_surf.shape, sigma, rng, correlation_px)

        # Fingers press for the middle half of the clip, so the same recording exercises
        # both the empty-surface case and the contact case.
        t = i / max(n_frames - 1, 1)
        if 0.25 < t < 0.75 and n_fingers:
            phase = (t - 0.25) / 0.5
            for f in range(n_fingers):
                cx = int(width * (0.25 + 0.12 * f) + 60 * np.sin(phase * 2 * np.pi + f))
                cy = int(height * 0.45 + 40 * np.cos(phase * 2 * np.pi + f * 0.7))
                depth[(xx - cx) ** 2 + (yy - cy) ** 2 <= 9**2] -= press_mm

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
        "notes": (
            f"{n_fingers} fingers at {press_mm}mm; wall {d_surf.min():.0f}-{d_surf.max():.0f}mm; "
            + (
                f"range-dependent noise sd {sigma.min():.1f}-{sigma.max():.1f}mm"
                if range_noise
                else f"flat gaussian noise sd {noise_mm}mm"
            )
        ),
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
    parser.add_argument("--noise-mm", type=float, default=2.0,
                        help="flat noise sd, used only with --flat-noise")
    parser.add_argument("--flat-noise", action="store_true",
                        help="uniform noise instead of the physical z^2 model")
    parser.add_argument("--near-mm", type=float, default=1000.0)
    parser.add_argument("--far-mm", type=float, default=2800.0)
    parser.add_argument("--press-mm", type=float, default=18.0)
    parser.add_argument("--correlation-px", type=float, default=1.5,
                        help="spatial correlation length of the noise; 0 for white noise")
    parser.add_argument("--temporal-gain", type=float, default=0.5,
                        help="noise reduction from the SDK temporal filter; 1.0 for raw")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    return generate(
        args.name, args.seconds, args.fps, args.width, args.height,
        args.fingers, args.noise_mm, args.overwrite,
        near_mm=args.near_mm, far_mm=args.far_mm, press_mm=args.press_mm,
        range_noise=not args.flat_noise, correlation_px=args.correlation_px,
        temporal_gain=args.temporal_gain,
    )


if __name__ == "__main__":
    sys.exit(main())
