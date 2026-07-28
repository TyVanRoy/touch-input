"""Window and input handling for the operator UI.

Three display modes, because the rig changes shape depending on what hardware is present:

  controller  Laptop only. Debug imagery with the surface view as an inset. This is what
              you use with no projector attached, and what you use standing at the wall.
  projector   Debug on the laptop, surface view fullscreen on the projector output. The
              event configuration.
  combined    One window, debug and surface side by side. Good for screen recording, and
              for showing someone what the system is doing without a second display.

The mode only changes where pixels go; the pipeline is identical in all three.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from enum import Enum

import cv2
import numpy as np

from ..config import UIConfig
from . import views

log = logging.getLogger(__name__)

CONTROLLER_WINDOW = "touchwall - controller"
SURFACE_WINDOW = "touchwall - surface"


class Action(str, Enum):
    NONE = "none"
    QUIT = "quit"
    RECALIBRATE_PLANE = "recalibrate_plane"
    ROI_UPDATED = "roi_updated"
    SAVE_BUNDLE = "save_bundle"
    CALIBRATE_HOMOGRAPHY = "calibrate_homography"
    GUIDED_CALIBRATION = "guided_calibration"
    CAPTURE_CORNERS = "capture_corners"
    CANCEL_PROCEDURE = "cancel_procedure"


@dataclass
class UIEvent:
    action: Action = Action.NONE
    roi_polygon: list[list[int]] | None = None


@dataclass
class FrameStats:
    """Whatever the operator needs to judge the health of the running system."""

    fps: float = 0.0
    capture_ms: float = 0.0
    detect_ms: float = 0.0
    track_ms: float = 0.0
    render_ms: float = 0.0
    touches: int = 0     # confirmed, tracked contacts
    candidates: int = 0  # raw blobs this frame, before tracking
    rejected: int = 0
    surface_summary: str = "no surface model"
    surface_ok: bool = False
    mapping_summary: str = "no mapping"
    source: str = "camera"
    extra: list[tuple[str, tuple[int, int, int]]] = field(default_factory=list)


class UI:
    """Owns the windows, the keyboard, and the ROI editor."""

    def __init__(self, config: UIConfig) -> None:
        self.config = config
        self.mode = config.mode
        self.view = "height"  # height | depth
        self.show_mask = config.show_mask

        self.roi_points: list[list[int]] = []
        self.roi_editing = False
        self._cursor: tuple[int, int] | None = None

        self._windows: list[str] = []
        self._shown = False
        # Set by the frame loop each frame; decides whether Esc cancels or quits.
        self.procedure_running = False
        self._open_windows()

    # -- windows --------------------------------------------------------------------

    def _open_windows(self) -> None:
        cv2.namedWindow(CONTROLLER_WINDOW, cv2.WINDOW_NORMAL)
        cv2.setMouseCallback(CONTROLLER_WINDOW, self._on_mouse)
        self._windows.append(CONTROLLER_WINDOW)

        if self.mode == "projector":
            cv2.namedWindow(SURFACE_WINDOW, cv2.WINDOW_NORMAL)
            self._windows.append(SURFACE_WINDOW)
            self._place_on_projector()

    def _place_on_projector(self) -> None:
        """Move the surface window onto the projector display and fullscreen it.

        Fails soft: if the projector is not attached the window simply stays on the
        primary display, which is exactly what you want while developing without one.
        """
        try:
            from screeninfo import get_monitors

            monitors = get_monitors()
            index = self.config.projector_display
            if index >= len(monitors):
                log.warning(
                    "projector_display %d requested but only %d monitor(s) present; "
                    "leaving the surface window on the primary display",
                    index,
                    len(monitors),
                )
                return

            monitor = monitors[index]
            cv2.moveWindow(SURFACE_WINDOW, monitor.x, monitor.y)
            cv2.setWindowProperty(SURFACE_WINDOW, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
            log.info(
                "surface view on display %d (%dx%d at %d,%d)",
                index, monitor.width, monitor.height, monitor.x, monitor.y,
            )
        except Exception as exc:  # noqa: BLE001 - screeninfo fails in odd ways per platform
            log.warning("could not place window on the projector display: %s", exc)

    def window_closed(self) -> bool:
        """Has the operator closed a window with its title-bar X?

        This has to be asked *before* the next imshow, because cv2.imshow silently
        recreates any window that does not exist. Without this check, closing the window
        just makes it reappear on the next frame -- an unkillable loop that also defeats
        Task Manager's End Task, since that sends WM_CLOSE and the loop reopens the
        window before Windows gives up.
        """
        if not self._shown:
            return False  # nothing has been displayed yet; nothing can have been closed

        for window in self._windows:
            try:
                if cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                    return True
            except cv2.error:
                return True  # the window handle is gone entirely
        return False

    def close(self) -> None:
        for window in self._windows:
            try:
                cv2.destroyWindow(window)
            except cv2.error:
                pass
        self._windows.clear()

        try:
            cv2.destroyAllWindows()
            # HighGUI processes window teardown inside waitKey, so without pumping it a
            # few times the windows can linger after the process thinks it has exited.
            for _ in range(4):
                cv2.waitKey(1)
        except cv2.error:
            pass

    # -- ROI editing ----------------------------------------------------------------

    def begin_roi(self) -> None:
        self.roi_points = []
        self.roi_editing = True
        log.info("ROI: click corners, [enter] to accept, [backspace] to undo, [esc] to cancel")

    def _on_mouse(self, event: int, x: int, y: int, flags: int, param) -> None:
        if not self.roi_editing:
            return
        if event == cv2.EVENT_MOUSEMOVE:
            self._cursor = (x, y)
        elif event == cv2.EVENT_LBUTTONDOWN:
            self.roi_points.append([int(x), int(y)])
        elif event == cv2.EVENT_RBUTTONDOWN and self.roi_points:
            self.roi_points.pop()

    # -- per-frame ------------------------------------------------------------------

    def show(
        self,
        depth_mm: np.ndarray,
        detection,
        surface,
        mapping,
        stats: FrameStats,
        t_min: float,
        t_max: float,
        tracks: list | None = None,
    ) -> UIEvent:
        """Draw one frame and return whatever the operator asked for."""
        # Ask before drawing: imshow below would recreate a window the operator just closed.
        if self.window_closed():
            log.info("window closed by the operator; shutting down")
            return UIEvent(Action.QUIT)

        status = self._status_lines(stats)

        # While editing, the ROI being drawn takes precedence over the stored one.
        roi_polygon = self.roi_points if self.roi_editing else (
            list(map(list, np.asarray(self.roi_points))) if self.roi_points else None
        )
        if self.roi_editing and self._cursor and self.roi_points:
            roi_polygon = self.roi_points + [list(self._cursor)]

        controller = views.render_controller(
            depth_mm=depth_mm,
            detection=detection,
            surface=surface,
            status_lines=status,
            tracks=tracks,
            roi_polygon=roi_polygon,
            roi_in_progress=self.roi_editing,
            view=self.view,
            colormap=self.config.colormap,
            t_min=t_min,
            t_max=t_max,
            show_mask=self.show_mask,
        )

        surface_image = self._render_surface(detection, mapping, tracks)

        if self.mode == "combined":
            cv2.imshow(CONTROLLER_WINDOW, _side_by_side(controller, surface_image))
        elif self.mode == "projector":
            cv2.imshow(CONTROLLER_WINDOW, controller)
            cv2.imshow(SURFACE_WINDOW, surface_image)
        else:  # controller
            cv2.imshow(CONTROLLER_WINDOW, _with_inset(controller, surface_image))

        self._shown = True
        return self._handle_key(cv2.waitKey(1) & 0xFF)

    def _render_surface(self, detection, mapping, tracks=None) -> np.ndarray:
        points: list[tuple[float, float]] = []
        labels: list[str] | None = None
        ids: list[int] | None = None

        if mapping is not None:
            # Prefer tracked contacts: they carry stable IDs, which is what the surface
            # view is ultimately showing. Fall back to raw candidates before the tracker
            # has confirmed anything, so the view is not blank while you press.
            if tracks:
                points = [tuple(p) for p in mapping.to_surface([t.cam_xy for t in tracks])]
                labels = [f"#{t.id}" for t in tracks]
                ids = [t.id for t in tracks]
            elif detection is not None and detection.touches:
                points = [tuple(p) for p in mapping.to_surface(
                    [c.cam_xy for c in detection.touches]
                )]

        return views.render_surface(
            points,
            size=(960, 540),
            provisional=mapping.provisional if mapping else True,
            calibrated=mapping is not None,
            labels=labels,
            color_ids=ids,
        )

    def _status_lines(self, stats: FrameStats) -> list[tuple[str, tuple[int, int, int]]]:
        total_ms = stats.capture_ms + stats.detect_ms + stats.track_ms + stats.render_ms
        lines = [
            (f"{stats.fps:5.1f} fps   {total_ms:4.1f} ms/frame   [{stats.source}]", views.WHITE),
            (
                f"  capture {stats.capture_ms:4.1f}  detect {stats.detect_ms:4.1f}"
                f"  track {stats.track_ms:4.1f}  render {stats.render_ms:4.1f}",
                views.DIM,
            ),
            (
                f"touches {stats.touches}   blobs {stats.candidates}"
                f"   rejected {stats.rejected}",
                views.GREEN if stats.touches else views.DIM,
            ),
            (stats.surface_summary, views.GREEN if stats.surface_ok else views.RED),
            (stats.mapping_summary, views.DIM),
        ]
        lines.extend(stats.extra)

        if self.roi_editing:
            lines.append(("", views.DIM))
            lines.append((f"ROI: {len(self.roi_points)} corners placed", views.YELLOW))
            lines.append(("  click to add, right-click undo", views.YELLOW))
            lines.append(("  [enter] accept  [esc] cancel", views.YELLOW))
        elif self.procedure_running:
            lines.append(("", views.DIM))
            lines.append(("[esc] cancel procedure", views.YELLOW))
        else:
            lines.append(("", views.DIM))
            lines.append(("[g] guided calibration  [c] capture corners", views.DIM))
            lines.append(("[p] plane  [r] roi (mouse)  [v] view  [m] mask", views.DIM))
            lines.append(("[s] save frame  [q] quit", views.DIM))

        return lines

    def _handle_key(self, key: int) -> UIEvent:
        if key in (255, -1):  # no key pressed
            return UIEvent()

        if self.roi_editing:
            if key in (13, 10):  # enter
                if len(self.roi_points) >= 3:
                    self.roi_editing = False
                    log.info("ROI accepted with %d corners", len(self.roi_points))
                    return UIEvent(Action.ROI_UPDATED, [list(p) for p in self.roi_points])
                log.warning("need at least 3 corners for an ROI (4 also enables the surface view)")
            elif key == 27:  # esc
                self.roi_editing = False
                self.roi_points = []
                log.info("ROI edit cancelled")
            elif key == 8:  # backspace
                if self.roi_points:
                    self.roi_points.pop()
            return UIEvent()

        char = chr(key) if 32 <= key < 127 else ""

        # Esc cancels a running procedure rather than quitting: an operator with hands on
        # the wall reaching for "stop this" must not take the whole server down.
        if key == 27:
            return UIEvent(Action.CANCEL_PROCEDURE if self.procedure_running else Action.QUIT)
        if char == "q":
            return UIEvent(Action.QUIT)
        if char == "g":
            return UIEvent(Action.GUIDED_CALIBRATION)
        if char == "c":
            return UIEvent(Action.CAPTURE_CORNERS)
        if char == "p":
            return UIEvent(Action.RECALIBRATE_PLANE)
        if char == "h":
            return UIEvent(Action.CALIBRATE_HOMOGRAPHY)
        if char == "s":
            return UIEvent(Action.SAVE_BUNDLE)
        if char == "r":
            self.begin_roi()
        elif char == "v":
            self.view = "depth" if self.view == "height" else "height"
        elif char == "m":
            self.show_mask = not self.show_mask

        return UIEvent()


def _with_inset(main: np.ndarray, inset: np.ndarray, fraction: float = 0.32) -> np.ndarray:
    """Composite the surface view into the bottom-right of the controller view."""
    height, width = main.shape[:2]
    inset_width = int(width * fraction)
    inset_height = int(inset_width * inset.shape[0] / inset.shape[1])

    if inset_height >= height or inset_width >= width:
        return main

    resized = cv2.resize(inset, (inset_width, inset_height), interpolation=cv2.INTER_AREA)
    margin = 10
    x = width - inset_width - margin
    y = height - inset_height - margin

    out = main.copy()
    out[y : y + inset_height, x : x + inset_width] = resized
    cv2.rectangle(out, (x - 1, y - 1), (x + inset_width, y + inset_height), views.DIM, 1)
    return out


def _side_by_side(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    """Scale two images to a common height and lay them out horizontally."""
    height = max(left.shape[0], right.shape[0])

    def scaled(image: np.ndarray) -> np.ndarray:
        if image.shape[0] == height:
            return image
        width = int(image.shape[1] * height / image.shape[0])
        return cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)

    return np.hstack([scaled(left), scaled(right)])
