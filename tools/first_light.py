"""First light: prove the depth camera works before anything else is built.

Run this whenever the rig is unpacked, re-cabled, or behaving oddly. It answers the
questions that otherwise get misdiagnosed as pipeline bugs: is the camera there, is it
on a USB 3 link, is it actually delivering frames at the rate we asked for, and is the
depth image full of real measurements rather than holes.

    python tools/first_light.py
    python tools/first_light.py --width 640 --height 480 --frames 120
"""

from __future__ import annotations

import argparse
import sys
import time

import numpy as np
import pyrealsense2 as rs

# A D455-class camera on a USB 2 link silently drops to a fraction of the bandwidth we
# need. It still streams, which is why this failure mode wastes so much time downstream.
WANTED_USB = ("3.1", "3.2")


def describe_devices() -> list[rs.device]:
    ctx = rs.context()
    devices = list(ctx.query_devices())

    if not devices:
        print("No RealSense device found.")
        print("  - check the cable is in a USB 3 port (blue, or marked SS)")
        print("  - use the active cable that shipped with the camera, no hubs")
        print("  - unplug/replug and re-run")
        return []

    for i, dev in enumerate(devices):
        print(f"Device {i}")
        for key, attr in (
            ("name", rs.camera_info.name),
            ("serial", rs.camera_info.serial_number),
            ("firmware", rs.camera_info.firmware_version),
            ("usb type", rs.camera_info.usb_type_descriptor),
            ("product", rs.camera_info.product_line),
        ):
            value = dev.get_info(attr) if dev.supports(attr) else "?"
            print(f"  {key:9s} {value}")

        if dev.supports(rs.camera_info.usb_type_descriptor):
            usb = dev.get_info(rs.camera_info.usb_type_descriptor)
            if not usb.startswith(WANTED_USB):
                print(f"  WARNING: link negotiated as USB {usb}, expected 3.x.")
                print("           Depth will be bandwidth-limited. Fix the cable/port first.")

    return devices


def list_depth_profiles(dev: rs.device) -> None:
    """Show what this specific unit can actually stream, at a glance."""
    profiles = set()
    for sensor in dev.query_sensors():
        for profile in sensor.get_stream_profiles():
            if profile.stream_type() != rs.stream.depth:
                continue
            video = profile.as_video_stream_profile()
            profiles.add((video.width(), video.height(), profile.fps()))

    print("\nAvailable depth profiles:")
    for width, height, fps in sorted(profiles, reverse=True):
        print(f"  {width}x{height} @ {fps}fps")


def stream_test(width: int, height: int, fps: int, n_frames: int) -> bool:
    print(f"\nStreaming depth {width}x{height} @ {fps}fps for {n_frames} frames...")

    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_stream(rs.stream.depth, width, height, rs.format.z16, fps)

    try:
        profile = pipeline.start(config)
    except RuntimeError as exc:
        print(f"  FAILED to start stream: {exc}")
        print("  If this profile is unsupported, try --width 640 --height 480.")
        return False

    try:
        depth_sensor = profile.get_device().first_depth_sensor()
        # Metres per depth unit. Never hardcode this -- it is per-device state and can be
        # changed by a preset. Everything downstream converts through it.
        units = depth_sensor.get_depth_scale()
        print(f"  depth scale: {units} m/unit ({units * 1000:.3f} mm/unit)")

        # Discard the first few frames: auto-exposure has not settled and they are not
        # representative of steady-state quality.
        for _ in range(10):
            pipeline.wait_for_frames()

        coverage: list[float] = []
        centre_depths: list[float] = []
        start = time.perf_counter()

        for _ in range(n_frames):
            frames = pipeline.wait_for_frames()
            depth = frames.get_depth_frame()
            if not depth:
                continue

            raw = np.asanyarray(depth.get_data())
            coverage.append(float(np.count_nonzero(raw)) / raw.size)

            centre = raw[height // 2, width // 2]
            if centre:
                centre_depths.append(float(centre) * units * 1000.0)

        elapsed = time.perf_counter() - start
    finally:
        pipeline.stop()

    achieved = n_frames / elapsed if elapsed > 0 else 0.0
    mean_coverage = float(np.mean(coverage)) * 100 if coverage else 0.0

    print(f"  achieved:    {achieved:.1f} fps over {elapsed:.1f}s (asked for {fps})")
    print(f"  coverage:    {mean_coverage:.1f}% of pixels have a depth value")
    if centre_depths:
        print(
            f"  centre px:   {np.mean(centre_depths):.0f}mm "
            f"(sd {np.std(centre_depths):.1f}mm over {len(centre_depths)} frames)"
        )
    else:
        print("  centre px:   no valid depth at image centre")

    ok = True
    if achieved < fps * 0.9:
        print(f"  WARNING: frame rate {achieved:.1f} is well below the requested {fps}.")
        print("           Suspect USB bandwidth or a busy machine.")
        ok = False
    if mean_coverage < 60:
        print(f"  WARNING: only {mean_coverage:.1f}% depth coverage.")
        print("           Aim at a textured surface 0.5-3m away, out of direct sun.")
        ok = False

    # Standard deviation at a fixed point is the honest preview of touch stability: it is
    # the noise floor that t_min_mm has to clear.
    if centre_depths and np.std(centre_depths) > 8:
        print(f"  NOTE: centre-pixel noise is {np.std(centre_depths):.1f}mm unfiltered.")
        print("        The temporal filter will cut this substantially. Not fatal here.")

    return ok


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--width", type=int, default=848)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--frames", type=int, default=60)
    args = parser.parse_args()

    print(f"pyrealsense2 {rs.__version__}\n")

    devices = describe_devices()
    if not devices:
        return 1

    list_depth_profiles(devices[0])

    ok = stream_test(args.width, args.height, args.fps, args.frames)

    print("\n" + ("FIRST LIGHT OK" if ok else "FIRST LIGHT: issues above, read before continuing"))
    return 0 if ok else 2


if __name__ == "__main__":
    sys.exit(main())
