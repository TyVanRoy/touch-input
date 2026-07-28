"""Pipeline wiring and the main loop.

    python -m touchwall                          live camera
    python -m touchwall --mock recordings/x      replay a recording, no hardware
    python -m touchwall --ui combined            debug and surface side by side

The loop is instrumented per stage from the outset. The latency budget (spec section 5)
is ~40ms server-side, and the only way to know whether it holds is to have measured it
all along rather than reconstructing it at the end.
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np

from .calibration.plane import (
    DEFAULT_SURFACE_PATH,
    SurfaceModel,
    build_surface_model,
    load_surface,
    median_depth,
    roi_mask_from_polygon,
)
from .capture import MockCamera, open_camera
from .commands import CommandError, dispatch
from .config import REPO_ROOT, Config
from .control import DEFAULT_CONTROL_PORT, ControlServer
from .demo_server import DemoServer
from .detection import detect
from .mapping import Mapping, map_touches, provisional_from_roi
from .membrane import (
    DEFAULT_MEMBRANE_PATH,
    build_membrane_surface,
    dent_pressure,
    detect_dents,
    load_membrane_surface,
)
from .outputs import Broadcaster, TuioOutput, WebSocketOutput
from .tracker import Tracker
from .types import DepthFrame
from .ui import UI, Action, FrameStats

log = logging.getLogger("touchwall")

DEBUG_DUMP_DIR = REPO_ROOT / "debug_dumps"

# Status-panel grey, imported once rather than reaching into the views module per frame.
views_dim = (150, 150, 150)


class Pipeline:
    """Holds the mutable state the loop and the hotkeys both touch."""

    def __init__(self, config: Config, camera, source_label: str) -> None:
        self.config = config
        self.camera = camera
        self.source_label = source_label

        self.surface: SurfaceModel | None = None
        self.mapping: Mapping | None = None
        self.roi_polygon: list[list[int]] | None = None
        self.membrane_rig = config.rig == "membrane_rear"

        self.tracker = Tracker(
            config.tracker,
            config.touch,
            # Dent depth is a real pressure axis and runs the opposite way to band
            # position, so the two rigs need different mappings to 0..1.
            pressure_fn=(lambda mm: dent_pressure(mm, config.membrane))
            if self.membrane_rig
            else None,
        )

        if self.membrane_rig:
            log.info("rig: membrane_rear -- touch is a deformation, not an object")

        # State the control commands read, and the flags they set for the frame loop to
        # act on. Commands never touch the camera or the surface directly -- they ask, and
        # the loop does it between frames.
        self.last_stats: dict = {}
        self.last_blob_positions: list[tuple[float, float]] = []
        self.calibration_requested = False
        self.bundle_requested = False
        self.shutdown_requested = False
        self.procedure = None  # a running guided calibration, if any

        self._load_existing_calibration()

    # -- control hooks ---------------------------------------------------------------

    def request_calibration(self) -> None:
        self.calibration_requested = True

    def request_bundle(self) -> Path:
        self.bundle_requested = True
        return DEBUG_DUMP_DIR

    def request_shutdown(self) -> None:
        self.shutdown_requested = True

    def start_procedure(self, name: str):
        """Begin a guided calibration. Replaces any procedure already running."""
        from . import procedures

        self.procedure = procedures.build(name)
        log.info("procedure '%s' started: %s", name, self.procedure.step.prompt)
        return self.procedure

    def cancel_procedure(self) -> None:
        if self.procedure is not None and not self.procedure.finished:
            self.procedure.cancel()
            log.info("procedure cancelled")

    def invalidate_caches(self) -> None:
        """Drop derived arrays after a config change.

        The threshold and area fields key their caches on the config values that produced
        them, so those evict themselves. The ROI border ring does not -- it is a
        cached_property keyed on nothing.
        """
        if self.surface is not None:
            self.surface.__dict__.pop("border_ring", None)

    def detect_frame(self, depth_mm):
        """Run whichever detector this rig uses.

        Both produce the same TouchCandidate contract, so everything downstream --
        tracking, mapping, outputs, the UI -- is identical either way.
        """
        if self.membrane_rig:
            return detect_dents(depth_mm, self.surface, self.config.membrane)
        return detect(depth_mm, self.surface, self.config.touch)

    # -- calibration ----------------------------------------------------------------

    @property
    def calib_path(self) -> Path:
        return DEFAULT_MEMBRANE_PATH if self.membrane_rig else DEFAULT_SURFACE_PATH

    def _load_existing_calibration(self) -> None:
        """Pick up whatever the last session left behind, if it still fits."""
        if self.membrane_rig:
            surface = load_membrane_surface(
                self.config.membrane, DEFAULT_MEMBRANE_PATH, self.camera.intrinsics
            )
        else:
            surface = load_surface(DEFAULT_SURFACE_PATH, self.camera.intrinsics)
        if surface is not None:
            self.surface = surface
            if surface.roi_mask is not None and self.config.surface.roi:
                self.roi_polygon = self.config.surface.roi
                self._rebuild_mapping()
            ok, summary = surface.is_healthy(self.config.surface.min_coverage)
            log.info("loaded surface model: %s", summary)
        elif self.config.surface.roi:
            self.roi_polygon = self.config.surface.roi
            self._rebuild_mapping()

    def recalibrate_plane(self, frames: list[np.ndarray]) -> None:
        """Rebuild the surface model from a burst of frames of the clear surface."""
        roi_mask = None
        if self.roi_polygon:
            roi_mask = roi_mask_from_polygon(self.roi_polygon, frames[0].shape)

        median = median_depth(frames)
        try:
            if self.membrane_rig:
                # No plane fit: the relaxed membrane is the reference, and its per-frame
                # baseline is recomputed spatially rather than assumed flat.
                self.surface = build_membrane_surface(
                    median, self.camera.intrinsics, self.config.membrane, roi_mask
                )
            else:
                self.surface = build_surface_model(
                    median, self.camera.intrinsics, self.config.surface, roi_mask
                )
        except RuntimeError as exc:
            # A failed fit must not kill the server mid-event; keep the old model.
            log.error("plane calibration failed: %s", exc)
            return

        ok, summary = self.surface.is_healthy(self.config.surface.min_coverage)
        log.log(logging.INFO if ok else logging.WARNING, "plane calibration: %s", summary)
        self.surface.save(self.calib_path)

        # Heights are now measured against a different surface, so every live track is
        # based on stale geometry. Starting clean beats emitting a burst of spurious
        # moves and ups.
        self.tracker.reset()

    def set_roi(self, polygon: list[list[int]], shape: tuple[int, int]) -> None:
        self.roi_polygon = polygon
        self._rebuild_mapping()

        if self.surface is not None:
            # Re-mask the existing model rather than forcing a full recalibration: the
            # plane has not changed, only which part of it we care about.
            mask = roi_mask_from_polygon(polygon, shape)
            self.surface.roi_mask = mask
            self.surface.valid = self.surface.valid & mask
            self.surface.__dict__.pop("border_ring", None)  # cached; ROI just changed
            self.surface.save(self.calib_path)

        log.info("ROI set with %d corners", len(polygon))

    def use_default_roi(self) -> None:
        """An inset rectangle covering most of the frame.

        Only for replay. On a live rig the ROI is where the operator masks off the floor,
        the ceiling and the bystanders, and guessing at that is worse than having none --
        but a recording has already framed itself, and requiring four clicks before
        anything appears makes replay needlessly awkward.
        """
        intrinsics = self.camera.intrinsics
        inset_x = int(intrinsics.width * 0.06)
        inset_y = int(intrinsics.height * 0.06)
        self.roi_polygon = [
            [inset_x, inset_y],
            [intrinsics.width - inset_x, inset_y],
            [intrinsics.width - inset_x, intrinsics.height - inset_y],
            [inset_x, intrinsics.height - inset_y],
        ]
        self._rebuild_mapping()

    def _rebuild_mapping(self) -> None:
        if not self.roi_polygon:
            return
        mapping = provisional_from_roi(self.roi_polygon)
        if mapping is not None:
            self.mapping = mapping
            log.info("provisional mapping built from the 4-corner ROI")
        elif len(self.roi_polygon) != 4:
            log.info(
                "ROI has %d corners; the surface view needs exactly 4 to build a "
                "provisional mapping",
                len(self.roi_polygon),
            )

    # -- status ---------------------------------------------------------------------

    def surface_status(self) -> tuple[str, bool]:
        if self.surface is None:
            return "NO SURFACE MODEL - press [p] on a clear surface", False
        ok, summary = self.surface.is_healthy(self.config.surface.min_coverage)
        return summary, ok

    def mapping_status(self) -> str:
        if self.mapping is None:
            return "no mapping - draw a 4-corner ROI with [r]"
        if self.mapping.provisional:
            return "mapping: provisional (ROI quad)"
        return f"mapping: calibrated, err {self.mapping.reprojection_error:.4f}"


def save_debug_bundle(frame: DepthFrame, pipeline: Pipeline, detection) -> Path:
    """Dump everything needed to reproduce this exact frame offline."""
    DEBUG_DUMP_DIR.mkdir(parents=True, exist_ok=True)
    path = DEBUG_DUMP_DIR / f"frame_{time.strftime('%Y%m%d_%H%M%S')}.npz"

    payload = {
        "depth_mm": frame.depth_mm,
        "frame_idx": frame.frame_idx,
        "t_min_mm": pipeline.config.touch.t_min_mm,
        "t_max_mm": pipeline.config.touch.t_max_mm,
        "candidates": np.array([c.cam_xy for c in detection.candidates], dtype=np.float32)
        if detection and detection.candidates
        else np.zeros((0, 2), dtype=np.float32),
    }
    if pipeline.surface is not None:
        payload["d_surf"] = pipeline.surface.d_surf
        payload["surface_valid"] = pipeline.surface.valid

    np.savez_compressed(path, **payload)
    log.info("saved debug bundle to %s", path)
    return path


def build_outputs(config: Config, enabled: bool) -> Broadcaster:
    """Bring up the broadcast outputs, tolerating any that cannot start.

    A port already in use is a nuisance, not a reason to refuse to track touches -- the
    operator may well have a stale instance running and no console to fix it from.
    """
    if not enabled:
        log.info("outputs disabled")
        return Broadcaster([])

    outputs: list = []
    for name, factory in (
        ("websocket", lambda: WebSocketOutput(config.outputs.ws_port)),
        ("tuio", lambda: TuioOutput(config.outputs.tuio_port)),
    ):
        try:
            outputs.append(factory())
        except Exception as exc:  # noqa: BLE001
            log.error("%s output failed to start: %s", name, exc)

    return Broadcaster(outputs)


def run(
    config: Config,
    mock_dir: str | None,
    ui_mode: str | None,
    outputs_enabled: bool = True,
    serve_demo: bool = True,
    demo_port: int = 8080,
    control_port: int | None = DEFAULT_CONTROL_PORT,
    control_token: str | None = None,
) -> int:
    if ui_mode:
        config.ui.mode = ui_mode

    try:
        camera = open_camera(config.camera, mock_dir)
    except Exception as exc:  # noqa: BLE001 - report cleanly rather than traceback at the operator
        log.error("could not open camera: %s", exc)
        if mock_dir is None:
            log.error("run 'python tools/first_light.py' to diagnose the hardware")
        return 1

    source = f"mock {Path(mock_dir).name}" if mock_dir else "camera"
    pipeline = Pipeline(config, camera, source)
    broadcaster = build_outputs(config, outputs_enabled)
    demo = DemoServer(demo_port) if (serve_demo and outputs_enabled) else None

    control: ControlServer | None = None
    if control_port:
        try:
            control = ControlServer(port=control_port, token=control_token)
        except Exception as exc:  # noqa: BLE001 - a control channel is not worth aborting for
            log.error("control channel failed to start: %s", exc)

    ui = UI(config.ui)

    frame_times: deque[float] = deque(maxlen=30)
    capture_ms = detect_ms = track_ms = render_ms = 0.0

    # Calibration needs a burst of frames, but they arrive one per loop iteration; when
    # this is non-empty the loop is collecting rather than detecting.
    collecting: list[np.ndarray] | None = None

    if mock_dir is not None:
        # A recording carries its own geometry, so calibrate from the clip rather than
        # trusting a surface.npz left behind by a live session on a different wall.
        pipeline.surface = None
        pipeline.tracker.reset()
        collecting = []
        if not pipeline.roi_polygon:
            pipeline.use_default_roi()
        log.info("replay: calibrating the surface from the recording's first frames")

    log.info("running: %s, ui mode '%s'", source, config.ui.mode)
    if pipeline.surface is None and mock_dir is None:
        log.info("no surface model yet -- clear the surface and press [p]")

    try:
        last = time.perf_counter()
        for frame in camera.frames():
            now = time.perf_counter()
            capture_ms = (now - last) * 1000.0
            frame_times.append(now - last)
            last = now

            if collecting is not None:
                collecting.append(frame.depth_mm)
                if len(collecting) >= config.surface.calib_frames:
                    pipeline.recalibrate_plane(collecting)
                    collecting = None

            detection = None
            touches = []
            if pipeline.surface is not None and collecting is None:
                started = time.perf_counter()
                detection = pipeline.detect_frame(frame.depth_mm)
                detect_ms = (time.perf_counter() - started) * 1000.0

                started = time.perf_counter()
                touches = pipeline.tracker.update(detection.touches, frame.timestamp)
                map_touches(touches, pipeline.mapping)
                track_ms = (time.perf_counter() - started) * 1000.0

                # A running procedure sees the same detections the outputs do, plus how
                # many contacts were newly confirmed this frame -- which is what its idle
                # check counts.
                if pipeline.procedure is not None and not pipeline.procedure.finished:
                    pipeline.procedure.update(
                        pipeline,
                        detection,
                        sum(1 for t in touches if t.phase == "down"),
                    )

                for touch in touches:
                    if touch.phase != "move":
                        log.debug(
                            "touch %d %s at (%.0f, %.0f) pressure %.2f",
                            touch.id, touch.phase, *touch.cam_xy, touch.pressure,
                        )

                # Outputs get the full current set plus this frame's ends, not just the
                # change events: TUIO's alive message has to enumerate every live contact,
                # and a coasting contact missing from the wire flickers in every client.
                broadcast_set = pipeline.tracker.current_touches()
                broadcast_set += [t for t in touches if t.phase == "up"]
                map_touches(broadcast_set, pipeline.mapping)
                broadcaster.send(broadcast_set, frame.timestamp)

            surface_summary, surface_ok = pipeline.surface_status()
            extra = []

            # The procedure prompt is the most important thing on screen while one runs:
            # the operator has their hands on the wall and is reading it, not the stats.
            if pipeline.procedure is not None:
                snap = pipeline.procedure.snapshot()
                colour = {
                    "running": (0, 255, 255),
                    "done": (80, 255, 80),
                    "failed": (60, 60, 255),
                    "cancelled": (150, 150, 150),
                }[snap["state"]]
                extra.append(
                    (
                        f"[{snap['step_index']}/{snap['total_steps']}] {snap['prompt']}",
                        colour,
                    )
                )
                if snap["message"] and snap["state"] == "running":
                    extra.append((f"  {snap['message']}", (60, 60, 255)))
                if snap["state"] == "running":
                    extra.append((f"  corners captured: {snap['corners_captured']}/4", views_dim))
                    extra.append(("  [esc] cancel", views_dim))

            if collecting is not None:
                extra.append(
                    (
                        f"CALIBRATING {len(collecting)}/{config.surface.calib_frames}"
                        " - keep the surface clear",
                        (0, 255, 255),
                    )
                )

            tracks = pipeline.tracker.active_tracks

            # What the control commands read. Recorded every frame so `status` and
            # `diagnostics` describe the live system rather than re-running detection.
            pipeline.last_blob_positions = (
                [c.cam_xy for c in detection.touches] if detection else []
            )
            pipeline.last_stats = {
                "fps": len(frame_times) / sum(frame_times) if sum(frame_times) > 0 else 0.0,
                "capture_ms": capture_ms,
                "detect_ms": detect_ms,
                "track_ms": track_ms,
                "render_ms": render_ms,
                "candidates": len(detection.touches) if detection else 0,
                "rejected": detection.rejected if detection else 0,
            }

            # Drain the control channel between frames: commands then see consistent state
            # and cannot race a detection pass.
            if control is not None:
                for cmd in control.drain():
                    try:
                        cmd.respond(dispatch(pipeline, cmd.name, cmd.params))
                    except CommandError as exc:
                        cmd.fail(str(exc), kind="invalid_request")
                    except Exception as exc:  # noqa: BLE001 - never kill the loop
                        log.exception("control command %r failed", cmd.name)
                        cmd.fail(f"{type(exc).__name__}: {exc}", kind="internal")

            if pipeline.calibration_requested:
                pipeline.calibration_requested = False
                log.info("calibration requested over the control channel")
                collecting = []

            if pipeline.bundle_requested:
                pipeline.bundle_requested = False
                save_debug_bundle(frame, pipeline, detection)

            if pipeline.shutdown_requested:
                log.info("shutdown requested over the control channel")
                break

            stats = FrameStats(
                fps=len(frame_times) / sum(frame_times) if sum(frame_times) > 0 else 0.0,
                capture_ms=capture_ms,
                detect_ms=detect_ms,
                track_ms=track_ms,
                render_ms=render_ms,
                touches=len(tracks),
                candidates=len(detection.touches) if detection else 0,
                rejected=detection.rejected if detection else 0,
                surface_summary=surface_summary,
                surface_ok=surface_ok,
                mapping_summary=pipeline.mapping_status(),
                source=source,
                extra=extra,
            )

            ui.procedure_running = (
                pipeline.procedure is not None and not pipeline.procedure.finished
            )

            started = time.perf_counter()
            event = ui.show(
                depth_mm=frame.depth_mm,
                detection=detection,
                surface=pipeline.surface,
                mapping=pipeline.mapping,
                stats=stats,
                t_min=config.touch.t_min_mm,
                t_max=config.touch.t_max_mm,
                tracks=tracks,
            )
            render_ms = (time.perf_counter() - started) * 1000.0

            if event.action == Action.QUIT:
                break
            if event.action == Action.RECALIBRATE_PLANE:
                log.info("calibrating: keep the surface clear...")
                collecting = []
            elif event.action == Action.ROI_UPDATED and event.roi_polygon:
                pipeline.set_roi(event.roi_polygon, frame.depth_mm.shape)
            elif event.action == Action.SAVE_BUNDLE:
                save_debug_bundle(frame, pipeline, detection)
            elif event.action == Action.GUIDED_CALIBRATION:
                pipeline.start_procedure("full_calibration")
            elif event.action == Action.CAPTURE_CORNERS:
                if pipeline.surface is None:
                    log.warning("capture corners needs a plane fit first -- press [p] or [g]")
                else:
                    pipeline.start_procedure("capture_corners")
            elif event.action == Action.CANCEL_PROCEDURE:
                pipeline.cancel_procedure()
            elif event.action == Action.CALIBRATE_HOMOGRAPHY:
                log.info("homography calibration arrives with the projector milestone")

    except KeyboardInterrupt:
        log.info("interrupted")
    finally:
        ui.close()
        broadcaster.close()
        if control is not None:
            control.close()
        if demo is not None:
            demo.close()
        camera.close()

    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="touchwall", description=__doc__)
    parser.add_argument("--config", default=None, help="path to config.yaml")
    parser.add_argument("--mock", default=None, help="replay a recordings/<name> directory")
    parser.add_argument(
        "--ui", default=None, choices=["controller", "projector", "combined"],
        help="override the display mode from config",
    )
    parser.add_argument(
        "--no-outputs", action="store_true", help="do not start the TUIO/WebSocket servers"
    )
    parser.add_argument(
        "--no-demo", action="store_true", help="do not serve demo/paint.html over HTTP"
    )
    parser.add_argument("--demo-port", type=int, default=8080)
    parser.add_argument(
        "--no-control", action="store_true",
        help="do not open the localhost control channel used by the MCP server",
    )
    parser.add_argument("--control-port", type=int, default=DEFAULT_CONTROL_PORT)
    parser.add_argument(
        "--control-token", default=None,
        help="require this token on control requests (for a shared machine)",
    )
    parser.add_argument("--verbose", "-v", action="store_true")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s  %(levelname)-7s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )

    return run(
        Config.load(args.config),
        args.mock,
        args.ui,
        outputs_enabled=not args.no_outputs,
        serve_demo=not args.no_demo,
        demo_port=args.demo_port,
        control_port=None if args.no_control else args.control_port,
        control_token=args.control_token,
    )


if __name__ == "__main__":
    sys.exit(main())
