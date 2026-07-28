"""End-to-end tests over recordings, plus the mapping and config plumbing.

The ghost regression here is the one that matters most in the field: it runs detection
over every frame of a surface with nothing touching it and insists on silence.
"""

from __future__ import annotations

import numpy as np
import pytest

from touchwall.calibration.plane import build_surface_model, median_depth
from touchwall.capture import MockCamera
from touchwall.config import RECORDINGS_DIR, Config
from touchwall.detection import detect
from touchwall.mapping import Mapping, order_quad, provisional_from_roi
from touchwall.tracker import Tracker

SYNTHETIC = RECORDINGS_DIR / "synthetic-touches"
EMPTY_WALL = RECORDINGS_DIR / "empty-wall"


def _load(recording):
    camera = MockCamera(recording, loop=False, realtime=False)
    return camera, [f.depth_mm for f in camera.frames()]


# -- mock camera ---------------------------------------------------------------------


@pytest.mark.skipif(not SYNTHETIC.exists(), reason="run tools/make_synthetic_recording.py")
def test_mock_camera_replays_frames():
    camera, frames = _load(SYNTHETIC)

    assert len(frames) == len(camera)
    assert frames[0].dtype == np.float32
    assert frames[0].shape == (camera.intrinsics.height, camera.intrinsics.width)
    # Converted to millimetres, not left as raw sensor units.
    assert 500 < float(np.median(frames[0])) < 6000


@pytest.mark.skipif(not SYNTHETIC.exists(), reason="run tools/make_synthetic_recording.py")
def test_mock_camera_loops():
    camera = MockCamera(SYNTHETIC, loop=True, realtime=False)
    stream = camera.frames()
    seen = [next(stream) for _ in range(len(camera) + 5)]

    assert len(seen) == len(camera) + 5
    assert seen[-1].frame_idx == len(camera) + 5  # index keeps climbing across the loop


def test_mock_camera_rejects_a_non_recording(tmp_path):
    with pytest.raises(FileNotFoundError):
        MockCamera(tmp_path)


# -- the ghost regression ------------------------------------------------------------


def _range_aware(config: Config) -> Config:
    config.touch.threshold_mode = "range_aware"
    return config


def _seeded_surface(frames, intrinsics, config, roi_mask=None):
    """A surface fit with a fixed RANSAC seed.

    build_surface_model defaults to an unseeded generator, so the plane it picks -- and
    therefore whether a marginal noise blob clears the threshold -- varies run to run.
    Fine in production, fatal in a test: it made the ghost assertion below pass locally
    and fail on a fresh clone.
    """
    return build_surface_model(
        median_depth(frames), intrinsics, config, roi_mask, rng=np.random.default_rng(20260726)
    )


@pytest.mark.skipif(not SYNTHETIC.exists(), reason="run tools/make_synthetic_recording.py")
def test_no_ghosts_reach_a_client_on_an_untouched_surface():
    """The guarantee that actually matters, and the real form of spec M2.

    A single-frame noise blob is not a ghost touch as far as any client is concerned --
    the tracker's confirm_frames gate absorbs it and nothing is ever broadcast. So this
    asserts on tracked contacts rather than raw detections.

    Measured at the detection layer the same clip yields 0-1 blobs per 45 idle frames
    depending on the RANSAC seed, against 254 for a scalar threshold. None survive
    confirmation.
    """
    config = _range_aware(Config())
    camera, frames = _load(SYNTHETIC)
    surface = _seeded_surface(frames[:30], camera.intrinsics, config.surface)
    tracker = Tracker(config.tracker, config.touch)

    confirmed = 0
    for index, frame in enumerate(frames[: len(frames) // 4]):
        for event in tracker.update(detect(frame, surface, config.touch).touches, index / 30.0):
            confirmed += event.phase == "down"

    assert confirmed == 0, f"{confirmed} ghost contacts were confirmed and broadcast"


@pytest.mark.skipif(not SYNTHETIC.exists(), reason="run tools/make_synthetic_recording.py")
def test_raw_ghost_blobs_stay_rare_on_an_untouched_surface():
    """The detection-layer figure, bounded rather than asserted to be exactly zero.

    Being honest about the margin here is the point: range-aware thresholding reduces raw
    ghost blobs by roughly two orders of magnitude, it does not eliminate them.
    """
    config = _range_aware(Config())
    camera, frames = _load(SYNTHETIC)
    surface = _seeded_surface(frames[:30], camera.intrinsics, config.surface)

    idle = frames[: len(frames) // 4]
    ghosts = sum(len(detect(f, surface, config.touch).touches) for f in idle)

    assert ghosts <= 2, f"{ghosts} raw ghost blobs across {len(idle)} untouched frames"


@pytest.mark.skipif(not SYNTHETIC.exists(), reason="run tools/make_synthetic_recording.py")
def test_a_scalar_threshold_ghosts_at_the_far_end_of_the_wall():
    """Why range-aware thresholding exists, pinned as a test.

    A single t_min sized for the near edge is roughly one sigma at 2.8m, so the far side
    of the wall lights up with noise blobs. This is the addendum's prediction that ghosts
    are a far-corner phenomenon specifically -- if this test ever starts passing with
    zero ghosts, the synthetic corpus has quietly become unrealistic again.
    """
    config = Config()
    config.touch.threshold_mode = "scalar"  # the v1.0 behaviour, pinned explicitly
    camera, frames = _load(SYNTHETIC)
    surface = _seeded_surface(frames[:30], camera.intrinsics, config.surface)

    ghost_x = [
        c.cam_xy[0]
        for f in frames[: len(frames) // 4]
        for c in detect(f, surface, config.touch).touches
    ]

    assert len(ghost_x) > 20, "expected the scalar threshold to ghost on this corpus"
    # The wall recedes to the right in this scene, so ghosts must cluster on that side.
    assert np.median(ghost_x) > surface.shape[1] * 0.5


@pytest.mark.skipif(
    not EMPTY_WALL.exists(),
    reason="record one with: python tools/record_frames.py empty-wall --seconds 60",
)
def test_no_ghosts_on_the_real_empty_wall():
    """The same guarantee against real stereo noise off a real wall. Milestone M2.

    This is the test that arbitrates range-aware thresholding. Everything claimed about it
    so far rests on synthetic noise generated from the same z^2 model the thresholds are
    derived from, which is partly circular.

    When this first runs, check *where* the raw ghost blobs are as well as how many. The
    model predicts they cluster at the far end of the wall. If they are spread uniformly,
    the model is wrong and should be reconsidered rather than retuned.
    """
    config = Config()
    camera, frames = _load(EMPTY_WALL)
    surface = _seeded_surface(
        frames[: config.surface.calib_frames], camera.intrinsics, config.surface
    )

    ok, summary = surface.is_healthy(config.surface.min_coverage)
    assert ok, f"plane fit on the empty wall is unhealthy: {summary}"

    tracker = Tracker(config.tracker, config.touch)
    confirmed = 0
    raw = 0
    for index, frame in enumerate(frames):
        candidates = detect(frame, surface, config.touch).touches
        raw += len(candidates)
        for event in tracker.update(candidates, index / 30.0):
            confirmed += event.phase == "down"

    # Nothing may reach a client. Raw blobs are reported for diagnosis, not asserted to
    # be zero -- real stereo noise will produce some, and the confirmation gate is what
    # the guarantee actually rests on.
    assert confirmed == 0, (
        f"{confirmed} ghost contacts confirmed over {len(frames)} frames of empty wall "
        f"({raw} raw blobs). Raise touch.t_min_mm or touch.confirm_frames."
    )


@pytest.mark.skipif(not SYNTHETIC.exists(), reason="run tools/make_synthetic_recording.py")
def test_all_fingers_are_found_while_pressing():
    """No dropouts: the clip presses five fingers for its middle half."""
    config = _range_aware(Config())
    camera, frames = _load(SYNTHETIC)
    surface = _seeded_surface(frames[:30], camera.intrinsics, config.surface)

    counts = [len(detect(f, surface, config.touch).touches) for f in frames]

    # The generator presses for the middle half of the clip; identify those frames by
    # index rather than by "something was detected", so a stray far-field blob elsewhere
    # cannot quietly pad the count and make a dropout look like a pass.
    n = len(frames)
    pressing = [c for i, c in enumerate(counts) if 0.25 < i / (n - 1) < 0.75]
    idle = [c for i, c in enumerate(counts) if not 0.25 < i / (n - 1) < 0.75]

    assert len(pressing) == n // 2
    # All five real fingers on every pressing frame. An occasional sixth is a far-field
    # noise blob clearing even the raised threshold; the tracker's confirm_frames gate is
    # what stops those reaching a client.
    assert min(pressing) == 5, "dropped a finger while pressing"
    assert max(pressing) <= 6, f"too many spurious extras: {sorted(set(pressing))}"
    assert sum(idle) <= 3, f"{sum(idle)} detections on frames where nothing is touching"


# -- mapping -------------------------------------------------------------------------


def test_order_quad_normalizes_winding():
    corners = [[0, 0], [100, 0], [100, 80], [0, 80]]
    for rotation in range(4):
        rotated = corners[rotation:] + corners[:rotation]
        np.testing.assert_allclose(order_quad(rotated), order_quad(corners))


def test_order_quad_needs_four_points():
    with pytest.raises(ValueError):
        order_quad([[0, 0], [1, 1], [2, 2]])


def test_provisional_mapping_sends_roi_corners_to_the_unit_square():
    roi = [[100, 50], [700, 60], [690, 430], [110, 420]]
    mapping = provisional_from_roi(roi)

    assert mapping is not None and mapping.provisional

    mapped = mapping.to_surface(order_quad(roi))
    expected = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=np.float64)
    np.testing.assert_allclose(mapped, expected, atol=1e-6)


def test_provisional_mapping_puts_the_centre_in_the_middle():
    mapping = provisional_from_roi([[0, 0], [800, 0], [800, 400], [0, 400]])
    np.testing.assert_allclose(mapping.to_surface([(400, 200)])[0], [0.5, 0.5], atol=1e-6)


def test_provisional_mapping_needs_exactly_four_corners():
    assert provisional_from_roi([[0, 0], [10, 0], [10, 10], [0, 10], [5, 15]]) is None
    assert provisional_from_roi([[0, 0], [10, 0], [10, 10]]) is None


def test_points_outside_the_surface_are_not_clamped():
    """Callers must be able to tell 'at the edge' from 'off the surface'."""
    mapping = provisional_from_roi([[0, 0], [800, 0], [800, 400], [0, 400]])
    mapped = mapping.to_surface([(-80, 200)])[0]

    assert mapped[0] < 0


def test_mapping_save_load_round_trip(tmp_path):
    mapping = provisional_from_roi([[0, 0], [800, 0], [800, 400], [0, 400]])
    path = mapping.save(tmp_path / "h.npz")

    from touchwall.mapping import load_mapping

    loaded = load_mapping(path)
    assert loaded is not None
    np.testing.assert_allclose(loaded.matrix, mapping.matrix)
    assert loaded.provisional


def test_mapping_handles_an_empty_point_list():
    mapping = provisional_from_roi([[0, 0], [800, 0], [800, 400], [0, 400]])
    assert mapping.to_surface([]).shape == (0, 2)


# -- config --------------------------------------------------------------------------


def test_config_defaults_match_the_spec():
    config = Config()
    assert (config.camera.width, config.camera.height, config.camera.fps) == (848, 480, 30)
    assert (config.touch.t_min_mm, config.touch.t_max_mm) == (8.0, 35.0)
    assert (config.touch.area_min_px, config.touch.area_max_px) == (40, 1500)
    assert config.tracker.coast_ms == 200.0


def test_config_loads_nested_values(tmp_path):
    (tmp_path / "c.yaml").write_text(
        "touch:\n  t_min_mm: 12\n  hover_band:\n    enabled: true\n"
        "camera:\n  filters:\n    temporal:\n      alpha: 0.9\n",
        encoding="utf-8",
    )
    config = Config.load(tmp_path / "c.yaml")

    assert config.touch.t_min_mm == 12
    assert config.touch.hover_band.enabled is True
    assert config.camera.filters.temporal.alpha == 0.9
    assert config.touch.t_max_mm == 35.0  # untouched keys keep their defaults


def test_config_ignores_unknown_keys(tmp_path):
    """An old config against new code should still start."""
    (tmp_path / "c.yaml").write_text("touch:\n  t_min_mm: 9\n  nonsense: 1\n", encoding="utf-8")
    assert Config.load(tmp_path / "c.yaml").touch.t_min_mm == 9


def test_missing_config_file_falls_back_to_defaults(tmp_path):
    assert Config.load(tmp_path / "absent.yaml").touch.t_min_mm == 8.0
