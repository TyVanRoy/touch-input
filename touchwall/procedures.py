"""Guided calibration procedures: ordered steps with prompts and pass/fail.

Two things the operator (or an agent) can run:

  capture_corners     Touch the four corners of the active area in turn. Replaces
                      eyeballing them with a mouse in an obliquely-viewed depth image.
  full_calibration    Plane fit -> idle-surface check -> four corners -> summary. This is
                      the M5 field drill: unpack to painting on an unfamiliar wall.

**One state machine, not two.** `capture_corners` is `full_calibration` without its first
two steps. Building them separately would mean two implementations of "wait for a stable
contact at a target", which is the fiddly part.

Why touching the corners beats clicking them:

  - It puts the reference points where the detector actually measures. Detection reports
    the centroid of a blob's closest-to-surface quartile, which sits slightly off the
    geometric fingertip because of oblique-view smear. Defining the corners from detected
    touches folds that bias into the mapping instead of fighting it -- the same argument
    the spec makes for calibrating the homography with the fingers that will use it.
  - A wall is a skewed quadrilateral in an oblique depth view, and 20px of click error at
    the far edge is several centimetres of wall, where the pixel footprint is largest.

Procedures are driven by the frame loop, one `update()` per frame. They never block, never
touch the camera, and ask the pipeline for work through the same request_* hooks the
control commands use.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from enum import Enum

import numpy as np

log = logging.getLogger(__name__)

# Corner order matches mapping.order_quad's output, so a captured quad needs no re-sorting.
CORNER_NAMES = ["TOP-LEFT", "TOP-RIGHT", "BOTTOM-RIGHT", "BOTTOM-LEFT"]

HOLD_FRAMES = 6         # a contact must persist this long before sampling starts (~200ms)
SAMPLE_FRAMES = 15      # frames medianed per corner (~500ms), per the spec's homography routine
RELEASE_FRAMES = 3      # lift must persist this long before the next corner is armed
IDLE_CHECK_FRAMES = 60  # ~2s of watching a supposedly-clear surface
IDLE_GHOST_BUDGET = 2   # confirmed contacts tolerated during that window


class State(str, Enum):
    RUNNING = "running"
    DONE = "done"
    FAILED = "failed"
    CANCELLED = "cancelled"


@dataclass
class Step:
    name: str
    prompt: str
    detail: str = ""


@dataclass
class Procedure:
    """An ordered sequence of steps over the live pipeline."""

    name: str
    steps: list[Step]
    state: State = State.RUNNING
    index: int = 0
    message: str = ""
    results: dict = field(default_factory=dict)
    corners: list[list[int]] = field(default_factory=list)
    started_at: float = field(default_factory=time.time)

    # Per-step scratch.
    _samples: list[tuple[float, float]] = field(default_factory=list)
    _held: int = 0
    _released: int = 0
    _watched: int = 0
    _ghosts: int = 0
    _plane_requested: bool = False
    _plane_token: str | None = None

    @property
    def step(self) -> Step:
        return self.steps[min(self.index, len(self.steps) - 1)]

    @property
    def finished(self) -> bool:
        return self.state is not State.RUNNING

    def snapshot(self) -> dict:
        """Everything a UI or an agent needs to render or reason about progress."""
        return {
            "procedure": self.name,
            "state": self.state.value,
            "step": self.step.name,
            "step_index": min(self.index, len(self.steps) - 1) + 1,
            "total_steps": len(self.steps),
            "prompt": self.step.prompt if not self.finished else self.message,
            "detail": self.step.detail,
            "message": self.message,
            "corners_captured": len(self.corners),
            "corners": self.corners,
            "results": self.results,
            "elapsed_s": round(time.time() - self.started_at, 1),
        }

    def cancel(self) -> None:
        self.state = State.CANCELLED
        self.message = "cancelled"

    def _fail(self, message: str) -> None:
        self.state = State.FAILED
        self.message = message
        log.warning("%s failed: %s", self.name, message)

    def _advance(self) -> None:
        self._samples.clear()
        self._held = self._released = self._watched = self._ghosts = 0
        self._plane_requested = False
        self._plane_token = None
        self.index += 1
        if self.index >= len(self.steps):
            self.state = State.DONE
            self.message = "calibration complete"

    # -- per frame ------------------------------------------------------------------

    def update(self, pipeline, detection, confirmed_this_frame: int = 0) -> None:
        """Advance by one frame. Never blocks and never raises."""
        if self.finished:
            return

        handler = getattr(self, f"_step_{self.step.name}", None)
        if handler is None:
            self._fail(f"no handler for step {self.step.name!r}")
            return
        try:
            handler(pipeline, detection, confirmed_this_frame)
        except Exception as exc:  # noqa: BLE001 - a wizard must not kill the frame loop
            log.exception("procedure step %r raised", self.step.name)
            self._fail(f"{type(exc).__name__}: {exc}")

    # -- steps ----------------------------------------------------------------------

    def _step_plane_fit(self, pipeline, detection, confirmed) -> None:
        """Ask for a plane fit, then judge the result against the health thresholds."""
        if not self._plane_requested:
            self._plane_token = getattr(pipeline.surface, "created_at", None)
            pipeline.request_calibration()
            self._plane_requested = True
            return

        surface = pipeline.surface
        if surface is None:
            return  # still collecting frames
        if getattr(surface, "created_at", None) == self._plane_token:
            return  # same model as before; the new fit has not landed yet

        ok, summary = surface.is_healthy(pipeline.config.surface.min_coverage)
        self.results["plane"] = {
            "healthy": ok,
            "summary": summary,
            "rms_mm": round(getattr(surface, "rms_mm", 0.0), 2),
            "coverage": round(getattr(surface, "coverage", 0.0), 4),
        }
        if not ok:
            self._fail(
                f"plane fit is unhealthy: {summary}. Re-aim the camera, clear the surface, "
                f"or draw an ROI that excludes floor and ceiling, then start again."
            )
            return
        self._advance()

    def _step_check_idle(self, pipeline, detection, confirmed) -> None:
        """Watch a surface that should be clear, and count what gets through.

        Folds the M2 ghost check into calibration: it is the cheapest moment to discover
        that the thresholds do not suit this surface, and far better than finding out
        mid-session.
        """
        if pipeline.surface is None:
            self._fail("no surface model; the plane step did not complete")
            return

        self._watched += 1
        self._ghosts += confirmed

        if self._watched < IDLE_CHECK_FRAMES:
            return

        blobs = len(detection.touches) if detection else 0
        self.results["idle_check"] = {
            "frames": self._watched,
            "confirmed_contacts": self._ghosts,
            "budget": IDLE_GHOST_BUDGET,
            "blobs_last_frame": blobs,
        }
        if self._ghosts > IDLE_GHOST_BUDGET:
            self._fail(
                f"{self._ghosts} contacts confirmed on a surface that should be clear. "
                f"Either something is touching it, or the touch band is too low for this "
                f"surface -- raise touch.range_aware.k_noise (or t_min_mm in scalar mode) "
                f"and retry. Run diagnostics to see which region they are in."
            )
            return
        self._advance()

    def _step_corner(self, pipeline, detection, confirmed) -> None:
        """Wait for one stable contact, median its position, then wait for release."""
        if pipeline.surface is None:
            self._fail("no surface model; run a plane fit before capturing corners")
            return

        contacts = detection.touches if detection else []

        # Already sampled this corner: hold here until the finger lifts, so one long press
        # cannot be recorded as two corners.
        if len(self._samples) >= SAMPLE_FRAMES:
            if not contacts:
                self._released += 1
                if self._released >= RELEASE_FRAMES:
                    point = np.median(np.array(self._samples), axis=0)
                    self.corners.append([int(round(point[0])), int(round(point[1]))])
                    self._finish_corner(pipeline)
            else:
                self._released = 0
            return

        if len(contacts) > 1:
            # Two fingers down is ambiguous; say so rather than picking one.
            self._held = 0
            self._samples.clear()
            self.message = f"{len(contacts)} contacts -- use one finger only"
            return

        if not contacts:
            self._held = 0
            self._samples.clear()
            self.message = ""
            return

        self._held += 1
        self.message = ""
        if self._held >= HOLD_FRAMES:
            self._samples.append(contacts[0].cam_xy)

    def _finish_corner(self, pipeline) -> None:
        """Record the corner, and build the mapping once all four are in."""
        captured = len(self.corners)
        log.info("captured corner %d/4 at %s", captured, self.corners[-1])

        if captured < 4:
            self._advance()
            return

        spread = _quad_spread(self.corners)
        self.results["corners"] = {
            "points": self.corners,
            "min_edge_px": round(spread["min_edge"], 1),
            "area_px": round(spread["area"], 1),
        }

        if spread["min_edge"] < 40 or spread["area"] < 5000:
            # A degenerate quad produces a mapping that magnifies every error enormously.
            self._fail(
                f"the four corners are too close together (shortest edge "
                f"{spread['min_edge']:.0f}px). Touch the corners of the actual active "
                f"area, not four nearby points."
            )
            return

        pipeline.set_roi(self.corners, pipeline.surface.shape)
        self.results["mapping_built"] = pipeline.mapping is not None
        self._advance()


def _quad_spread(corners: list[list[int]]) -> dict:
    """Shortest edge and area of a quad, for rejecting degenerate captures."""
    from .mapping import order_quad

    points = order_quad(corners)
    edges = [
        float(np.hypot(*(points[(i + 1) % 4] - points[i]))) for i in range(4)
    ]
    # Shoelace formula.
    area = 0.5 * abs(
        sum(
            points[i][0] * points[(i + 1) % 4][1] - points[(i + 1) % 4][0] * points[i][1]
            for i in range(4)
        )
    )
    return {"min_edge": min(edges), "area": float(area)}


# -- procedure definitions -----------------------------------------------------------


def _corner_steps() -> list[Step]:
    return [
        Step(
            name="corner",
            prompt=f"Touch the {name} corner of the active area and hold",
            detail="Hold still until it registers, then lift before the next corner.",
        )
        for name in CORNER_NAMES
    ]


def capture_corners() -> Procedure:
    """Four touched corners -> ROI and provisional mapping. Needs an existing plane fit."""
    return Procedure(name="capture_corners", steps=_corner_steps())


def full_calibration() -> Procedure:
    """The field drill: plane, idle check, four corners."""
    return Procedure(
        name="full_calibration",
        steps=[
            Step(
                name="plane_fit",
                prompt="Clear the surface completely -- fitting the plane",
                detail="No hands, no props. Takes about a second.",
            ),
            Step(
                name="check_idle",
                prompt="Keep the surface clear -- checking for false touches",
                detail="Watching a couple of seconds to confirm the thresholds suit this surface.",
            ),
            *_corner_steps(),
        ],
    )


BUILDERS = {
    "capture_corners": capture_corners,
    "full_calibration": full_calibration,
}


def build(name: str) -> Procedure:
    if name not in BUILDERS:
        raise KeyError(f"unknown procedure {name!r}; known: {', '.join(sorted(BUILDERS))}")
    return BUILDERS[name]()
