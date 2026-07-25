"""Record depth frames to disk for offline development.

The recordings are the project's test corpus: real stereo noise off a real wall, which is
what the detection thresholds actually have to survive. Synthetic blobs cannot tell you
whether t_min_mm is set correctly; a recording of an empty wall can.

    python tools/record_frames.py empty-wall --seconds 60
    python tools/record_frames.py five-fingers --seconds 15 --countdown 5
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pyrealsense2 as rs

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from touchwall.capture import _build_filters  # noqa: E402
from touchwall.config import RECORDINGS_DIR, Config  # noqa: E402

WARMUP_FRAMES = 10


def record(
    name: str,
    seconds: float,
    countdown: int,
    config: Config,
    overwrite: bool,
) -> int:
    out_dir = RECORDINGS_DIR / name
    if out_dir.exists():
        if not overwrite:
            print(f"{out_dir} already exists. Pass --overwrite to replace it.")
            return 1
        shutil.rmtree(out_dir)

    frames_dir = out_dir / "frames"
    frames_dir.mkdir(parents=True)

    cam = config.camera
    pipeline = rs.pipeline()
    rs_config = rs.config()
    rs_config.enable_stream(rs.stream.depth, cam.width, cam.height, rs.format.z16, cam.fps)

    profile = pipeline.start(rs_config)
    try:
        depth_scale = profile.get_device().first_depth_sensor().get_depth_scale()
        filters = _build_filters(cam.filters)

        processed = None
        for _ in range(WARMUP_FRAMES):
            depth = pipeline.wait_for_frames().get_depth_frame()
            if depth:
                for f in filters:
                    depth = f.process(depth)
                processed = depth

        if processed is None:
            print("No depth frames during warm-up. Is the camera occluded or unplugged?")
            return 1

        # Post-filter intrinsics, since decimation would change them.
        intr = processed.profile.as_video_stream_profile().intrinsics

        for remaining in range(countdown, 0, -1):
            print(f"  recording '{name}' in {remaining}...", flush=True)
            time.sleep(1.0)

        print(f"RECORDING {seconds:.0f}s -- go.", flush=True)

        count = 0
        start = time.perf_counter()
        while time.perf_counter() - start < seconds:
            depth = pipeline.wait_for_frames().get_depth_frame()
            if not depth:
                continue
            for f in filters:
                depth = f.process(depth)

            # Store the raw uint16: compact on disk, and identical to what the live
            # camera hands the pipeline before the millimetre conversion.
            raw = np.asanyarray(depth.get_data())
            np.save(frames_dir / f"{count:06d}.npy", raw)
            count += 1

            if count % 30 == 0:
                elapsed = time.perf_counter() - start
                print(f"  {count} frames ({elapsed:.0f}s)", flush=True)

        elapsed = time.perf_counter() - start
    finally:
        pipeline.stop()

    meta = {
        "name": name,
        "recorded_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "frames": count,
        "seconds": round(elapsed, 2),
        "fps": round(count / elapsed, 2) if elapsed else 0,
        "depth_scale": depth_scale,
        "intrinsics": {
            "width": intr.width,
            "height": intr.height,
            "fx": intr.fx,
            "fy": intr.fy,
            "ppx": intr.ppx,
            "ppy": intr.ppy,
        },
        # Snapshot the filter settings: a recording made with the temporal filter off is
        # a different animal, and six months from now nobody will remember which was which.
        "camera_config": {
            "width": cam.width,
            "height": cam.height,
            "fps": cam.fps,
            "filters": {
                "decimation": cam.filters.decimation.enabled,
                "disparity_domain": cam.filters.disparity_domain,
                "spatial": cam.filters.spatial.enabled,
                "temporal": cam.filters.temporal.enabled,
                "hole_filling": cam.filters.hole_filling.enabled,
            },
        },
    }

    with open(out_dir / "meta.json", "w", encoding="utf-8") as handle:
        json.dump(meta, handle, indent=2)

    size_mb = sum(p.stat().st_size for p in frames_dir.glob("*.npy")) / 1e6
    print(f"\nSaved {count} frames ({meta['fps']} fps, {size_mb:.0f} MB) to {out_dir}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", help="recording name, e.g. empty-wall")
    parser.add_argument("--seconds", type=float, default=15.0)
    parser.add_argument("--countdown", type=int, default=3, help="seconds before recording starts")
    parser.add_argument("--config", default=None)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    return record(
        name=args.name,
        seconds=args.seconds,
        countdown=args.countdown,
        config=Config.load(args.config),
        overwrite=args.overwrite,
    )


if __name__ == "__main__":
    sys.exit(main())
