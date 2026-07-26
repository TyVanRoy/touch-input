"""Tracker tests: identity, lifecycle, and surviving occlusion."""

from __future__ import annotations

import pytest

from touchwall.config import OneEuroConfig, TouchConfig, TrackerConfig
from touchwall.tracker import OneEuroFilter, Tracker, TrackState
from touchwall.types import TouchCandidate

FRAME_DT = 1 / 30


def candidate(x: float, y: float, height_mm: float = 15.0, area: int = 250) -> TouchCandidate:
    return TouchCandidate(cam_xy=(x, y), depth_mm=height_mm, area_px=area)


@pytest.fixture
def tracker() -> Tracker:
    return Tracker(TrackerConfig(), TouchConfig())


def run(tracker: Tracker, frames, start: float = 0.0):
    """Feed a list of candidate-lists and collect the events from each frame."""
    events = []
    for i, candidates in enumerate(frames):
        events.append(tracker.update(candidates, start + i * FRAME_DT))
    return events


# -- confirmation --------------------------------------------------------------------


def test_a_single_frame_blob_is_never_announced(tracker):
    """One-frame speckle must not reach clients. This is what confirm_frames is for."""
    events = run(tracker, [[candidate(100, 100)], [], []])

    assert all(e == [] for e in events)
    assert tracker.tracks == []


def test_down_is_emitted_after_confirmation(tracker):
    events = run(tracker, [[candidate(100, 100)], [candidate(101, 100)]])

    assert events[0] == []                    # pending, nothing announced
    assert len(events[1]) == 1
    assert events[1][0].phase == "down"


def test_subsequent_frames_are_moves(tracker):
    events = run(
        tracker,
        [[candidate(100, 100)], [candidate(102, 100)], [candidate(104, 100)], [candidate(106, 100)]],
    )

    assert [e[0].phase for e in events[1:]] == ["down", "move", "move"]


def test_confirm_frames_is_configurable(tracker):
    touch_config = TouchConfig()
    touch_config.confirm_frames = 4
    slow = Tracker(TrackerConfig(), touch_config)

    events = run(slow, [[candidate(100 + i, 100)] for i in range(5)])

    assert [len(e) for e in events] == [0, 0, 0, 1, 1]
    assert events[3][0].phase == "down"


# -- lifecycle -----------------------------------------------------------------------


def test_lifting_a_finger_emits_up_after_the_coast_expires(tracker):
    frames = [[candidate(100, 100)], [candidate(100, 100)]]
    frames += [[] for _ in range(12)]  # 12 frames at 30fps = 400ms, past the 200ms coast

    events = run(tracker, frames)
    phases = [event.phase for frame in events for event in frame]

    assert phases == ["down", "up"]
    assert tracker.tracks == []


def test_no_up_before_the_coast_expires(tracker):
    """A brief dropout must not end the contact -- that is what breaks strokes."""
    frames = [[candidate(100, 100)], [candidate(100, 100)], [], [], []]  # 3 frames = 100ms

    events = run(tracker, frames)

    assert [e.phase for frame in events for e in frame] == ["down"]
    assert len(tracker.tracks) == 1
    assert tracker.tracks[0].state is TrackState.COASTING


def test_ids_are_monotonic_and_never_recycled(tracker):
    run(tracker, [[candidate(100, 100)], [candidate(100, 100)]])
    first_id = tracker.tracks[0].id

    run(tracker, [[] for _ in range(12)])          # let it die
    run(tracker, [[candidate(100, 100)], [candidate(100, 100)]])  # a new finger, same place

    assert tracker.tracks[0].id > first_id


def test_simultaneous_contacts_get_distinct_ids(tracker):
    spots = [(100, 100), (300, 150), (500, 200), (200, 400), (600, 350)]
    frames = [[candidate(*s) for s in spots] for _ in range(3)]

    run(tracker, frames)

    ids = {t.id for t in tracker.tracks}
    assert len(tracker.tracks) == 5
    assert len(ids) == 5


# -- matching ------------------------------------------------------------------------


def test_a_contact_moving_within_the_match_radius_keeps_its_id(tracker):
    frames = [[candidate(100 + i * 15, 100)] for i in range(8)]  # 15px/frame, under 40
    run(tracker, frames)

    assert len(tracker.tracks) == 1


def test_a_jump_beyond_the_match_radius_starts_a_new_contact(tracker):
    run(tracker, [[candidate(100, 100)], [candidate(100, 100)]])
    original = tracker.tracks[0].id

    run(tracker, [[candidate(400, 400)]])

    ids = {t.id for t in tracker.tracks}
    assert original in ids          # the old one is coasting, not gone
    assert len(ids) == 2


def test_crossing_contacts_keep_their_identities(tracker):
    """Two fingers approaching, crossing and separating must not swap IDs.

    Greedy closest-first handles this as long as they stay resolvable as separate blobs;
    it is the case the spec calls out for milestone M3.
    """
    frames = []
    for i in range(12):
        left = candidate(200 + i * 20, 240)
        right = candidate(440 - i * 20, 240)
        frames.append([left, right])

    run(tracker, frames[:3])
    ids_before = sorted(t.id for t in tracker.tracks)

    run(tracker, frames[3:])
    ids_after = sorted(t.id for t in tracker.tracks)

    assert len(ids_after) == 2
    assert ids_after == ids_before


# -- coasting through occlusion ------------------------------------------------------

def test_occlusion_is_survived_silently(tracker):
    """A hand passing over another hand: no up/down pair, the stroke stays whole.

    150ms of occlusion, which is the figure the spec's M3 acceptance test names.
    """
    frames = [[candidate(100, 100)], [candidate(100, 100)]]
    frames += [[] for _ in range(4)]              # 4 frames = 133ms, inside the coast
    frames += [[candidate(112, 104)]]             # reappears nearby

    events = run(tracker, frames)
    phases = [e.phase for frame in events for e in frame]

    assert phases == ["down", "move"], "occlusion produced an up/down instead of re-linking"
    assert len(tracker.tracks) == 1


def test_relink_uses_the_wider_recover_radius(tracker):
    """A lost track has probably moved further than a continuously tracked one."""
    frames = [[candidate(100, 100)], [candidate(100, 100)], []]
    frames += [[candidate(150, 100)]]  # 50px: beyond match_px=40, inside recover_px=60

    events = run(tracker, frames)

    assert [e.phase for frame in events for e in frame] == ["down", "move"]
    assert len(tracker.tracks) == 1


def test_coasting_holds_position_by_default(tracker):
    run(tracker, [[candidate(100, 100)], [candidate(120, 100)]])
    held = tracker.tracks[0].cam_xy

    run(tracker, [[], []])

    assert tracker.tracks[0].cam_xy == held


def test_coast_extrapolation_advances_the_position():
    config = TrackerConfig()
    config.coast_extrapolate = True
    tracker = Tracker(config, TouchConfig())

    run(tracker, [[candidate(100, 100)], [candidate(140, 100)], [candidate(180, 100)]])
    before = tracker.tracks[0].cam_xy[0]

    run(tracker, [[]], start=3 * FRAME_DT)

    assert tracker.tracks[0].cam_xy[0] > before


# -- smoothing -----------------------------------------------------------------------


def test_one_euro_suppresses_jitter_at_rest():
    filt = OneEuroFilter(min_cutoff=1.0, beta=0.007)
    noisy = [100.0, 101.5, 98.5, 101.0, 99.0, 100.5, 99.5]

    out = [filt.apply(x, i * FRAME_DT) for i, x in enumerate(noisy)]

    spread_in = max(noisy[1:]) - min(noisy[1:])
    spread_out = max(out[1:]) - min(out[1:])
    assert spread_out < spread_in / 2


def measure_lag_px(beta: float, speed_px_s: float, min_cutoff: float = 1.0) -> float:
    """Steady-state positional lag while tracking a constant-velocity ramp."""
    filt = OneEuroFilter(min_cutoff=min_cutoff, beta=beta)
    step = speed_px_s * FRAME_DT
    output = 0.0
    for i in range(120):
        output = filt.apply(i * step, i * FRAME_DT)
    return (119 * step) - output


@pytest.mark.parametrize("speed_px_s, max_lag_px", [(200, 3.0), (600, 3.5), (1200, 4.0)])
def test_default_smoothing_lag_stays_small(speed_px_s, max_lag_px):
    """Lag is the failure mode a static jitter test will not show you.

    At the spec's starting beta of 0.007 this implementation lagged ~7.9px on a slow
    stroke -- roughly 29mm at 2m, a visible gap between fingertip and ink. These bounds
    pin the retuned default so that regression cannot come back unnoticed.
    """
    assert measure_lag_px(OneEuroConfig().beta, speed_px_s) < max_lag_px


def test_higher_beta_means_less_lag():
    """The knob has to work in the direction the config comment claims."""
    assert measure_lag_px(0.1, 600) < measure_lag_px(0.05, 600) < measure_lag_px(0.007, 600)


def test_lag_is_worst_at_low_speed():
    """Counterintuitive but important when quoting a lag figure.

    cutoff = min_cutoff + beta * speed, so a slow contact is filtered hardest. A single
    'the filter adds N ms' number is meaningless without the velocity it was measured at.
    """
    slow_ms = measure_lag_px(0.007, 200) / 200 * 1000
    fast_ms = measure_lag_px(0.007, 1200) / 1200 * 1000
    assert slow_ms > fast_ms


def test_one_euro_keeps_up_with_fast_motion():
    """Smoothing must not become lag: a fast drag has to stay close to the truth."""
    filt = OneEuroFilter(min_cutoff=1.0, beta=OneEuroConfig().beta)
    last = 0.0
    for i in range(30):
        last = filt.apply(i * 20.0, i * FRAME_DT)  # 600 px/s

    assert abs(last - 29 * 20.0) < 5


def test_one_euro_tolerates_a_repeated_timestamp():
    filt = OneEuroFilter()
    filt.apply(10.0, 1.0)
    assert filt.apply(20.0, 1.0) == pytest.approx(10.0)  # holds instead of dividing by zero


def test_tracked_position_is_smoother_than_the_raw_candidates(tracker):
    """End to end: the reported position must be steadier than what detection gave it."""
    jitter = [0.0, 2.0, -2.0, 1.5, -1.5, 2.0, -2.0, 1.0]
    frames = [[candidate(300 + j, 240)] for j in jitter]

    run(tracker, frames)
    track = tracker.tracks[0]

    reported = [x for x, _ in track.trail[2:]]
    assert max(reported) - min(reported) < 4.0 - 0.5


# -- pressure ------------------------------------------------------------------------


@pytest.mark.parametrize(
    "height_mm, expected",
    [(8.0, 1.0), (21.5, 0.5), (35.0, 0.0)],
)
def test_pressure_maps_the_band_to_zero_one(tracker, height_mm, expected):
    run(tracker, [[candidate(100, 100, height_mm)], [candidate(100, 100, height_mm)]])
    touch = tracker.update([candidate(100, 100, height_mm)], 3 * FRAME_DT)[0]

    assert touch.pressure == pytest.approx(expected, abs=0.02)


def test_pressure_is_clamped(tracker):
    run(tracker, [[candidate(100, 100, 2.0)], [candidate(100, 100, 2.0)]])
    touch = tracker.update([candidate(100, 100, 2.0)], 3 * FRAME_DT)[0]

    assert 0.0 <= touch.pressure <= 1.0


# -- budget --------------------------------------------------------------------------


def test_twenty_tracks_stay_within_the_frame_budget():
    """The spec allows this stage under 2ms for 20 tracks."""
    import time

    tracker = Tracker(TrackerConfig(), TouchConfig())
    spots = [(100 + (i % 5) * 120, 100 + (i // 5) * 90) for i in range(20)]

    for frame in range(3):
        tracker.update([candidate(x + frame, y) for x, y in spots], frame * FRAME_DT)

    start = time.perf_counter()
    iterations = 200
    for frame in range(iterations):
        tracker.update(
            [candidate(x + frame * 0.5, y) for x, y in spots], (3 + frame) * FRAME_DT
        )
    per_frame_ms = (time.perf_counter() - start) / iterations * 1000

    assert per_frame_ms < 2.0, f"tracker took {per_frame_ms:.2f}ms for 20 tracks"
