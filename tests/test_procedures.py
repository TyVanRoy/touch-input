"""Guided calibration procedures.

Driven with synthetic detections, so the whole state machine is testable without a camera,
a wall, or a finger. That matters: this is the code path an operator uses standing at the
wall, which is the worst possible place to discover a bug in it.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pytest

from touchwall.config import Config, SurfaceConfig
from touchwall.detection import DetectionResult
from touchwall.procedures import (
    CORNER_NAMES,
    HOLD_FRAMES,
    IDLE_CHECK_FRAMES,
    IDLE_GHOST_BUDGET,
    RELEASE_FRAMES,
    SAMPLE_FRAMES,
    State,
    build,
    capture_corners,
    full_calibration,
)
from touchwall.types import TouchCandidate


# -- harness -------------------------------------------------------------------------


@dataclass
class FakePipeline:
    """Enough Pipeline surface for a procedure, with recording hooks."""

    config: Config = field(default_factory=Config)
    surface: object | None = None
    mapping: object | None = None
    roi_set_to: list | None = None
    calibrations: int = 0
    # What request_calibration() will install, and after how many frames.
    next_surface: object | None = None
    delay_frames: int = 2
    _pending: int = -1

    def request_calibration(self):
        self.calibrations += 1
        self._pending = self.delay_frames

    def set_roi(self, polygon, shape):
        self.roi_set_to = polygon
        self.mapping = object()

    def tick(self):
        """Simulate the frame loop installing a new surface a few frames later."""
        if self._pending > 0:
            self._pending -= 1
        elif self._pending == 0:
            self.surface = self.next_surface
            self._pending = -1


def detections(*points) -> DetectionResult:
    return DetectionResult(
        candidates=[
            TouchCandidate(cam_xy=p, depth_mm=15.0, area_px=250) for p in points
        ]
    )


EMPTY = DetectionResult(candidates=[])


def make_surface(clean_wall, intrinsics, rng, coverage: float = 1.0, rms: float = 1.0):
    from touchwall.calibration.plane import build_surface_model

    surface = build_surface_model(clean_wall, intrinsics, SurfaceConfig(), rng=rng)
    surface.coverage = coverage
    surface.rms_mm = rms
    surface.created_at = f"fit-{coverage}-{rms}"
    return surface


def press(procedure, pipeline, point, frames: int = HOLD_FRAMES + SAMPLE_FRAMES + 2):
    """Hold a contact at `point` long enough to be sampled, then release it."""
    for _ in range(frames):
        procedure.update(pipeline, detections(point))
    for _ in range(RELEASE_FRAMES + 1):
        procedure.update(pipeline, EMPTY)


@pytest.fixture
def surface(clean_wall, intrinsics, rng):
    return make_surface(clean_wall, intrinsics, rng)


@pytest.fixture
def pipeline(surface):
    return FakePipeline(surface=surface)


CORNERS = [(120, 90), (740, 110), (720, 420), (150, 400)]


# -- corner capture ------------------------------------------------------------------


def test_capture_corners_walks_all_four(pipeline):
    procedure = capture_corners()

    assert procedure.snapshot()["total_steps"] == 4
    for i, corner in enumerate(CORNERS):
        assert str(i + 1) in str(procedure.snapshot()["step_index"])
        press(procedure, pipeline, corner)

    assert procedure.state is State.DONE
    assert len(procedure.corners) == 4
    assert pipeline.roi_set_to == procedure.corners


def test_prompts_name_the_corner_in_order(pipeline):
    procedure = capture_corners()

    for name, corner in zip(CORNER_NAMES, CORNERS):
        assert name in procedure.snapshot()["prompt"]
        press(procedure, pipeline, corner)


def test_a_corner_is_the_median_of_its_samples(pipeline):
    """Median, not last sample: a fingertip wobbles while held."""
    procedure = capture_corners()

    jitter = [(400 + (i % 3) - 1, 240) for i in range(HOLD_FRAMES + SAMPLE_FRAMES + 2)]
    for point in jitter:
        procedure.update(pipeline, detections(point))
    for _ in range(RELEASE_FRAMES + 1):
        procedure.update(pipeline, EMPTY)

    assert procedure.corners[0] == [400, 240]


def test_a_brief_touch_does_not_register(pipeline):
    """Below the hold threshold is a brush past, not a deliberate corner touch."""
    procedure = capture_corners()

    for _ in range(HOLD_FRAMES - 1):
        procedure.update(pipeline, detections((400, 240)))
    for _ in range(RELEASE_FRAMES + 1):
        procedure.update(pipeline, EMPTY)

    assert procedure.corners == []
    assert procedure.snapshot()["step_index"] == 1


def test_one_long_press_cannot_fill_two_corners(pipeline):
    """The release gate. Without it, holding still would march through all four."""
    procedure = capture_corners()

    for _ in range(HOLD_FRAMES + SAMPLE_FRAMES + 200):
        procedure.update(pipeline, detections((400, 240)))

    assert len(procedure.corners) == 0        # not recorded until released
    assert procedure.snapshot()["step_index"] == 1

    for _ in range(RELEASE_FRAMES + 1):
        procedure.update(pipeline, EMPTY)

    assert len(procedure.corners) == 1


def test_two_contacts_are_refused_with_a_reason(pipeline):
    """Two fingers down is ambiguous; picking one silently would be worse."""
    procedure = capture_corners()

    for _ in range(HOLD_FRAMES + 4):
        procedure.update(pipeline, detections((300, 200), (500, 300)))

    assert procedure.corners == []
    assert "one finger" in procedure.snapshot()["message"]
    assert procedure.state is State.RUNNING


def test_lifting_mid_sample_restarts_that_corner(pipeline):
    procedure = capture_corners()

    for _ in range(HOLD_FRAMES + 3):
        procedure.update(pipeline, detections((400, 240)))
    procedure.update(pipeline, EMPTY)          # lifted early
    press(procedure, pipeline, (410, 250))

    assert procedure.corners == [[410, 250]]


def test_capture_corners_needs_a_surface():
    procedure = capture_corners()
    procedure.update(FakePipeline(surface=None), detections((400, 240)))

    assert procedure.state is State.FAILED
    assert "plane fit" in procedure.message


def test_a_degenerate_quad_is_rejected(pipeline):
    """Four nearby points produce a mapping that magnifies every error enormously."""
    procedure = capture_corners()

    for corner in [(400, 240), (410, 240), (410, 250), (400, 250)]:
        press(procedure, pipeline, corner)

    assert procedure.state is State.FAILED
    assert "too close together" in procedure.message
    assert pipeline.roi_set_to is None


def test_cancel_stops_a_procedure(pipeline):
    procedure = capture_corners()
    press(procedure, pipeline, CORNERS[0])

    procedure.cancel()
    press(procedure, pipeline, CORNERS[1])

    assert procedure.state is State.CANCELLED
    assert len(procedure.corners) == 1  # no further progress


# -- full calibration ----------------------------------------------------------------


def test_full_calibration_runs_plane_then_idle_then_corners(clean_wall, intrinsics, rng):
    fitted = make_surface(clean_wall, intrinsics, rng, coverage=1.0, rms=1.0)
    pipeline = FakePipeline(surface=None, next_surface=fitted)
    procedure = full_calibration()

    assert procedure.snapshot()["total_steps"] == 6  # plane, idle, 4 corners
    assert "Clear the surface" in procedure.snapshot()["prompt"]

    # Plane step: asks for a fit, waits for a new surface to land.
    for _ in range(6):
        procedure.update(pipeline, EMPTY)
        pipeline.tick()

    assert pipeline.calibrations == 1
    assert procedure.results["plane"]["healthy"] is True
    assert procedure.snapshot()["step"] == "check_idle"

    # Idle step: watch a clear surface.
    for _ in range(IDLE_CHECK_FRAMES + 1):
        procedure.update(pipeline, EMPTY, confirmed_this_frame=0)

    assert procedure.results["idle_check"]["confirmed_contacts"] == 0
    assert procedure.snapshot()["step"] == "corner"

    for corner in CORNERS:
        press(procedure, pipeline, corner)

    assert procedure.state is State.DONE
    assert procedure.results["mapping_built"] is True


def test_full_calibration_fails_on_an_unhealthy_plane(clean_wall, intrinsics, rng):
    bad = make_surface(clean_wall, intrinsics, rng, coverage=0.4, rms=1.0)
    pipeline = FakePipeline(surface=None, next_surface=bad)
    procedure = full_calibration()

    for _ in range(6):
        procedure.update(pipeline, EMPTY)
        pipeline.tick()

    assert procedure.state is State.FAILED
    assert "unhealthy" in procedure.message
    assert "Re-aim" in procedure.message   # tells the operator what to do next


def test_idle_check_fails_when_a_clear_surface_reports_contacts(clean_wall, intrinsics, rng):
    """Folds the M2 ghost check into calibration -- the cheapest moment to find this."""
    fitted = make_surface(clean_wall, intrinsics, rng)
    pipeline = FakePipeline(surface=None, next_surface=fitted)
    procedure = full_calibration()

    for _ in range(6):
        procedure.update(pipeline, EMPTY)
        pipeline.tick()

    for i in range(IDLE_CHECK_FRAMES + 1):
        procedure.update(pipeline, EMPTY, confirmed_this_frame=1 if i < 5 else 0)

    assert procedure.state is State.FAILED
    assert "should be clear" in procedure.message
    assert "k_noise" in procedure.message   # names the knob to change
    assert procedure.results["idle_check"]["confirmed_contacts"] > IDLE_GHOST_BUDGET


def test_idle_check_tolerates_its_budget(clean_wall, intrinsics, rng):
    fitted = make_surface(clean_wall, intrinsics, rng)
    pipeline = FakePipeline(surface=None, next_surface=fitted)
    procedure = full_calibration()

    for _ in range(6):
        procedure.update(pipeline, EMPTY)
        pipeline.tick()
    for i in range(IDLE_CHECK_FRAMES + 1):
        procedure.update(pipeline, EMPTY, confirmed_this_frame=1 if i == 0 else 0)

    assert procedure.state is State.RUNNING
    assert procedure.snapshot()["step"] == "corner"


# -- plumbing ------------------------------------------------------------------------


def test_build_rejects_an_unknown_procedure():
    with pytest.raises(KeyError, match="known"):
        build("not_a_procedure")


@pytest.mark.parametrize("name", ["capture_corners", "full_calibration"])
def test_snapshot_is_json_shaped(name):
    import json

    snapshot = build(name).snapshot()
    json.dumps(snapshot)  # must survive the control channel

    for key in ("procedure", "state", "step", "step_index", "total_steps", "prompt"):
        assert key in snapshot


def test_a_raising_step_fails_the_procedure_rather_than_the_loop(pipeline):
    """A wizard must never take the frame loop down with it."""
    procedure = capture_corners()
    procedure.steps[0].name = "nonexistent_step"

    procedure.update(pipeline, EMPTY)

    assert procedure.state is State.FAILED
    assert "no handler" in procedure.message


def test_updates_after_completion_are_ignored(pipeline):
    procedure = capture_corners()
    for corner in CORNERS:
        press(procedure, pipeline, corner)

    assert procedure.state is State.DONE
    press(procedure, pipeline, (500, 300))
    assert len(procedure.corners) == 4
