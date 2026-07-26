"""Camera interface.

Two implementations behind one protocol: the live RealSense, and a mock that replays
recorded frames from disk. Everything downstream is written against the protocol, so the
whole pipeline can be developed, tuned and regression-tested with no hardware attached.
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Iterator, Protocol

import numpy as np

from .config import CameraConfig, FiltersConfig
from .types import DepthFrame, Intrinsics

log = logging.getLogger(__name__)

# Frames captured immediately after the stream starts are not representative -- exposure
# and the temporal filter's history both need a moment to settle.
WARMUP_FRAMES = 10

RECONNECT_DELAY_S = 2.0


class Camera(Protocol):
    """The contract every frame source implements."""

    @property
    def intrinsics(self) -> Intrinsics: ...

    def frames(self) -> Iterator[DepthFrame]: ...

    def close(self) -> None: ...


class RealSenseCamera:
    """Live depth from a D400-series camera.

    Depth-only by design: the RGB stream is not needed for touch and streaming it eats
    USB bandwidth that the depth stream would rather have.
    """

    def __init__(self, config: CameraConfig) -> None:
        self.config = config
        self._pipeline = None
        self._filters: list = []
        self._depth_scale = 0.001
        self._intrinsics: Intrinsics | None = None
        self._frame_idx = 0
        self.start()

    # -- lifecycle ------------------------------------------------------------------

    def start(self) -> None:
        import pyrealsense2 as rs

        self._pipeline = rs.pipeline()
        cfg = rs.config()
        cfg.enable_stream(
            rs.stream.depth,
            self.config.width,
            self.config.height,
            rs.format.z16,
            self.config.fps,
        )

        profile = self._pipeline.start(cfg)

        # Per-device, and a preset can change it. Reading it is the only correct way to
        # get millimetres out of the raw uint16.
        self._depth_scale = profile.get_device().first_depth_sensor().get_depth_scale()

        self._filters = _build_filters(self.config.filters)
        self._prime()

        log.info(
            "camera started: %dx%d @ %dfps, depth scale %.6f m/unit",
            self.config.width,
            self.config.height,
            self.config.fps,
            self._depth_scale,
        )

    def _prime(self) -> None:
        """Burn the warm-up frames and read intrinsics off a fully processed frame.

        Intrinsics must come from the *processed* frame, not the source stream profile:
        the decimation filter changes the image size and therefore fx/fy/ppx/ppy. Taking
        them from the source profile silently corrupts every deprojection downstream --
        which shows up much later as a plane fit that will not converge.
        """
        assert self._pipeline is not None
        processed = None
        for _ in range(WARMUP_FRAMES):
            frames = self._pipeline.wait_for_frames()
            depth = frames.get_depth_frame()
            if depth:
                processed = self._apply_filters(depth)

        if processed is None:
            raise RuntimeError("camera produced no depth frames during warm-up")

        rs_intr = processed.profile.as_video_stream_profile().intrinsics
        self._intrinsics = Intrinsics(
            width=rs_intr.width,
            height=rs_intr.height,
            fx=rs_intr.fx,
            fy=rs_intr.fy,
            ppx=rs_intr.ppx,
            ppy=rs_intr.ppy,
            baseline_m=self._read_baseline_m(),
        )
        if (rs_intr.width, rs_intr.height) != (self.config.width, self.config.height):
            log.info(
                "post-filter resolution is %dx%d (decimation active); "
                "intrinsics taken from the processed frame",
                rs_intr.width,
                rs_intr.height,
            )

    def _read_baseline_m(self) -> float | None:
        """Stereo baseline from the device, in metres.

        Needed by range-aware thresholding, which models depth noise as
        z^2 * subpixel_err / (fx * baseline). Queried rather than assumed: it varies by
        model, and a wrong constant would silently skew the noise estimate everywhere.
        """
        import pyrealsense2 as rs

        try:
            sensor = self._pipeline.get_active_profile().get_device().first_depth_sensor()
            if sensor.supports(rs.option.stereo_baseline):
                return float(sensor.get_option(rs.option.stereo_baseline)) / 1000.0
        except Exception as exc:  # noqa: BLE001 - not worth failing startup over
            log.debug("could not read stereo baseline: %s", exc)

        log.info("device did not report a stereo baseline; range-aware thresholds will "
                 "fall back to the configured assumption")
        return None

    def close(self) -> None:
        if self._pipeline is not None:
            try:
                self._pipeline.stop()
            except RuntimeError:
                pass  # already stopped, or the device vanished; nothing to salvage
            self._pipeline = None

    # -- frames ---------------------------------------------------------------------

    @property
    def intrinsics(self) -> Intrinsics:
        if self._intrinsics is None:
            raise RuntimeError("camera not started")
        return self._intrinsics

    def _apply_filters(self, depth_frame):
        for f in self._filters:
            depth_frame = f.process(depth_frame)
        return depth_frame

    def frames(self) -> Iterator[DepthFrame]:
        """Yield frames forever, surviving hot-replug.

        A disconnected camera must never take the server down: the operator may well be
        mid-event with a foot through the cable.
        """
        while True:
            try:
                assert self._pipeline is not None
                frames = self._pipeline.wait_for_frames(timeout_ms=5000)
                depth = frames.get_depth_frame()
                if not depth:
                    continue

                processed = self._apply_filters(depth)
                raw = np.asanyarray(processed.get_data())

                # uint16 units -> millimetres. Holes stay at exactly 0.
                depth_mm = raw.astype(np.float32) * (self._depth_scale * 1000.0)

                self._frame_idx += 1
                yield DepthFrame(
                    depth_mm=depth_mm,
                    timestamp=time.perf_counter(),
                    frame_idx=self._frame_idx,
                )

            except RuntimeError as exc:
                log.warning("camera error (%s); attempting to reconnect", exc)
                self._reconnect()

    def _reconnect(self) -> None:
        self.close()
        attempt = 0
        while True:
            attempt += 1
            time.sleep(RECONNECT_DELAY_S)
            try:
                self.start()
                log.info("camera reconnected after %d attempt(s)", attempt)
                return
            except Exception as exc:  # noqa: BLE001 - retry on anything the SDK throws
                log.warning("reconnect attempt %d failed: %s", attempt, exc)


def _build_filters(cfg: FiltersConfig) -> list:
    """Assemble the SDK post-processing chain.

    Order matters. Intel's recommendation is to run spatial and temporal smoothing in the
    disparity domain, where stereo error is actually linear, then convert back. The
    literal order from the spec (straight depth-domain smoothing) is available by setting
    filters.disparity_domain false, so the two can be compared on real frames.
    """
    import pyrealsense2 as rs

    chain: list = []

    if cfg.decimation.enabled:
        dec = rs.decimation_filter()
        dec.set_option(rs.option.filter_magnitude, cfg.decimation.magnitude)
        chain.append(dec)

    if cfg.disparity_domain:
        chain.append(rs.disparity_transform(True))

    if cfg.spatial.enabled:
        spatial = rs.spatial_filter()
        spatial.set_option(rs.option.filter_magnitude, cfg.spatial.magnitude)
        spatial.set_option(rs.option.filter_smooth_alpha, cfg.spatial.alpha)
        spatial.set_option(rs.option.filter_smooth_delta, cfg.spatial.delta)
        chain.append(spatial)

    if cfg.temporal.enabled:
        # The single highest-value filter for touch stability: it is what stops a
        # stationary fingertip from flickering in and out of the touch band.
        temporal = rs.temporal_filter()
        temporal.set_option(rs.option.filter_smooth_alpha, cfg.temporal.alpha)
        temporal.set_option(rs.option.filter_smooth_delta, cfg.temporal.delta)
        temporal.set_option(rs.option.holes_fill, cfg.temporal.persistence)
        chain.append(temporal)

    if cfg.disparity_domain:
        chain.append(rs.disparity_transform(False))

    if cfg.hole_filling.enabled:
        hole = rs.hole_filling_filter()
        hole.set_option(rs.option.holes_fill, cfg.hole_filling.mode)
        chain.append(hole)

    return chain


class MockCamera:
    """Replays a recording made by tools/record_frames.py.

    Same protocol as the live camera, so it drives the entire pipeline -- detection,
    calibration, UI -- with no hardware. This is how tuning changes get compared against
    each other fairly: identical input frames every run.
    """

    def __init__(
        self,
        recording_dir: Path | str,
        loop: bool = True,
        realtime: bool = True,
        fps_override: float | None = None,
    ) -> None:
        self.dir = Path(recording_dir)
        self.loop = loop
        self.realtime = realtime  # False = replay as fast as possible, for tests

        meta_path = self.dir / "meta.json"
        if not meta_path.exists():
            raise FileNotFoundError(
                f"{self.dir} is not a recording (no meta.json). "
                f"Record one with: python tools/record_frames.py <name>"
            )

        with open(meta_path, "r", encoding="utf-8") as handle:
            self.meta = json.load(handle)

        self._intrinsics = Intrinsics.from_dict(self.meta["intrinsics"])
        self._depth_scale = float(self.meta.get("depth_scale", 0.001))
        self.fps = float(fps_override or self.meta.get("fps", 30))

        self.frame_paths = sorted((self.dir / "frames").glob("*.npy"))
        if not self.frame_paths:
            raise FileNotFoundError(f"no frames in {self.dir / 'frames'}")

        log.info(
            "mock camera: %d frames from %s (%dx%d)",
            len(self.frame_paths),
            self.dir.name,
            self._intrinsics.width,
            self._intrinsics.height,
        )

    @property
    def intrinsics(self) -> Intrinsics:
        return self._intrinsics

    def __len__(self) -> int:
        return len(self.frame_paths)

    def frames(self) -> Iterator[DepthFrame]:
        interval = 1.0 / self.fps if self.fps > 0 else 0.0
        frame_idx = 0

        while True:
            for path in self.frame_paths:
                started = time.perf_counter()

                # Recordings hold the raw uint16 so they stay compact; convert on load so
                # consumers see exactly what the live camera hands them.
                raw = np.load(path)
                depth_mm = raw.astype(np.float32) * (self._depth_scale * 1000.0)

                frame_idx += 1
                yield DepthFrame(
                    depth_mm=depth_mm,
                    timestamp=started,
                    frame_idx=frame_idx,
                )

                if self.realtime:
                    remaining = interval - (time.perf_counter() - started)
                    if remaining > 0:
                        time.sleep(remaining)

            if not self.loop:
                return

    def close(self) -> None:
        pass


def open_camera(
    config: CameraConfig,
    mock_dir: Path | str | None = None,
    **mock_kwargs,
) -> Camera:
    """Open whichever frame source was asked for."""
    if mock_dir is not None:
        return MockCamera(mock_dir, **mock_kwargs)
    return RealSenseCamera(config)
