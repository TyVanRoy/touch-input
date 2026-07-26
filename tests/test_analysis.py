"""Offline analysis: replay, sweeps, and the ranking that decides what 'best' means."""

from __future__ import annotations

import pytest

from touchwall.analysis import evaluate, list_recordings, replay, resolve, sweep
from touchwall.config import RECORDINGS_DIR, Config, TouchConfig

SYNTHETIC = RECORDINGS_DIR / "synthetic-touches"
needs_corpus = pytest.mark.skipif(
    not SYNTHETIC.exists(), reason="run tools/make_synthetic_recording.py"
)


def scalar(t_min: float = 8.0) -> TouchConfig:
    config = TouchConfig()
    config.threshold_mode = "scalar"
    config.t_min_mm = t_min
    return config


# -- discovery -----------------------------------------------------------------------


@needs_corpus
def test_list_recordings_reports_metadata():
    names = {r["name"] for r in list_recordings()}
    assert "synthetic-touches" in names

    entry = next(r for r in list_recordings() if r["name"] == "synthetic-touches")
    assert entry["frames"] > 0
    assert entry["synthetic"] is True  # generated, so it proves nothing about hardware


def test_resolve_names_a_missing_recording_helpfully():
    with pytest.raises(FileNotFoundError, match="Available"):
        resolve("definitely-not-a-recording")


# -- replay --------------------------------------------------------------------------


@needs_corpus
def test_replay_reports_both_failure_modes():
    """A result quoting only ghosts or only dropouts is not interpretable."""
    result = replay("synthetic-touches", expected=5)

    assert result["surface"]["healthy"] is True
    assert "ghost_blobs" in result
    assert "confirmed_ghost_contacts" in result
    assert "frames_with_all_contacts" in result
    assert result["max_simultaneous"] >= 5


@needs_corpus
def test_replay_is_reproducible():
    """The surface fit is seeded, so two runs must agree.

    Unseeded RANSAC moves marginal blobs in and out between runs, which makes two sweep
    rows incomparable -- the whole premise of a sweep.
    """
    first = replay("synthetic-touches", expected=5)
    second = replay("synthetic-touches", expected=5)

    assert first["ghost_blobs"] == second["ghost_blobs"]
    assert first["ids_issued"] == second["ids_issued"]


@needs_corpus
def test_a_scalar_threshold_ghosts_where_range_aware_does_not():
    """The comparison that justified making range_aware the default."""
    scalar_config = Config()
    scalar_config.touch.threshold_mode = "scalar"

    aware = replay("synthetic-touches", expected=5)
    plain = replay("synthetic-touches", config=scalar_config, expected=5)

    assert plain["ghost_blobs"] > aware["ghost_blobs"]
    assert plain["ids_issued"] > aware["ids_issued"]


@needs_corpus
def test_ghost_position_is_reported_when_ghosts_exist():
    """Where ghosts sit is more diagnostic than how many: the model predicts the far end."""
    config = Config()
    config.touch.threshold_mode = "scalar"

    result = replay("synthetic-touches", config=config)

    assert result["ghost_x_median_fraction"] > 0.5  # wall recedes to the right


# -- evaluate ------------------------------------------------------------------------


@needs_corpus
def test_evaluate_counts_ghosts_only_on_the_idle_portion():
    from touchwall.analysis import _surface, load_frames

    camera, frames = load_frames("synthetic-touches")
    surface = _surface(frames, camera, Config())

    strict = evaluate(frames, surface, TouchConfig(), idle_fraction=0.25)
    assert strict["idle_frames"] == len(frames) // 4


@needs_corpus
def test_raising_the_threshold_reduces_ghosts():
    """Sanity check on the knob the sweep exists to explore."""
    from touchwall.analysis import _surface, load_frames

    camera, frames = load_frames("synthetic-touches")
    surface = _surface(frames, camera, Config())

    loose = evaluate(frames, surface, scalar(6.0))
    tight = evaluate(frames, surface, scalar(30.0))

    assert tight["ghost_blobs"] < loose["ghost_blobs"]


# -- sweep ---------------------------------------------------------------------------


@needs_corpus
def test_sweep_evaluates_every_combination():
    result = sweep(
        "synthetic-touches",
        {"t_min_mm": [8, 20], "confirm_frames": [2, 3]},
        expected=5,
    )

    assert result["combinations_evaluated"] == 4
    assert result["truncated"] is False
    assert len(result["rows"]) == 4
    assert all("params" in row for row in result["rows"])


@needs_corpus
def test_sweep_ranks_fewer_spurious_tracks_higher_on_a_tie():
    """The ranking flaw this test exists to prevent.

    Rows that tie on ghosts and retention used to fall back to grid order, which reported
    a setting issuing twice as many track IDs as the winner. ids_issued breaks the tie.
    """
    result = sweep(
        "synthetic-touches",
        {"range_aware.k_noise": [2.5, 3.0]},
        expected=5,
    )

    best = result["best"]
    others = [r for r in result["rows"] if r is not best]
    for row in others:
        assert (
            best["confirmed_ghost_contacts"],
            best["ghost_blobs"],
            -best.get("frames_with_all_contacts", 0),
            best["ids_issued"],
        ) <= (
            row["confirmed_ghost_contacts"],
            row["ghost_blobs"],
            -row.get("frames_with_all_contacts", 0),
            row["ids_issued"],
        )


@needs_corpus
def test_sweep_says_so_when_it_truncates():
    """Silent truncation would read as 'swept the whole grid' when it wasn't."""
    result = sweep(
        "synthetic-touches",
        {"t_min_mm": [6, 8, 10, 12], "confirm_frames": [1, 2, 3]},
        max_combinations=5,
    )

    assert result["truncated"] is True
    assert result["combinations_evaluated"] == 5
    assert "max_combinations" in result["truncated_note"]


@needs_corpus
def test_sweep_does_not_mutate_the_caller_config():
    """Rows must be independent; a leaked mutation makes later rows meaningless."""
    config = Config()
    original = config.touch.t_min_mm

    sweep("synthetic-touches", {"t_min_mm": [25, 30]}, config=config)

    assert config.touch.t_min_mm == original


@needs_corpus
def test_sweep_rejects_an_unknown_key():
    with pytest.raises(AttributeError):
        sweep("synthetic-touches", {"not_a_field": [1, 2]})


@needs_corpus
def test_sweep_carries_its_caveat():
    """A sweep optimises one clip; adopting the winner blind is the obvious misuse."""
    result = sweep("synthetic-touches", {"t_min_mm": [8]})
    assert "one recording" in result["caveat"]
