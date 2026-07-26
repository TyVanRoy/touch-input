"""Offline analysis over recordings: replay, threshold sweeps, ghost localisation.

None of this needs a camera or a running pipeline, which is the point. The development
loop is *record once at the wall, then iterate offline* — and the slow part of that loop
has always been a human editing config.yaml, re-running replay, and eyeballing two
numbers. A sweep does the whole grid in one pass and reports the tradeoff.

Two failure modes matter and they pull in opposite directions: ghosts (detecting nothing)
and dropouts (missing something real). Every function here reports both, because a result
that only quotes one of them is not interpretable.
"""

from __future__ import annotations

import itertools
import json
import logging
from dataclasses import replace
from pathlib import Path
from typing import Iterable

import numpy as np

from .calibration.plane import build_surface_model, median_depth
from .capture import MockCamera
from .config import RECORDINGS_DIR, Config, TouchConfig
from .detection import detect
from .tracker import Tracker

log = logging.getLogger(__name__)

# Fixed so a sweep is reproducible: an unseeded RANSAC changes the fitted plane between
# runs, which moves marginal blobs in and out and makes two sweep rows incomparable.
SURFACE_SEED = 20260726


def list_recordings() -> list[dict]:
    """Every recording on disk, with the metadata needed to choose between them."""
    found = []
    if not RECORDINGS_DIR.exists():
        return found

    for directory in sorted(RECORDINGS_DIR.iterdir()):
        meta_path = directory / "meta.json"
        if not meta_path.exists():
            continue
        try:
            with open(meta_path, "r", encoding="utf-8") as handle:
                meta = json.load(handle)
        except (OSError, ValueError):
            continue
        found.append(
            {
                "name": directory.name,
                "frames": meta.get("frames"),
                "seconds": meta.get("seconds"),
                "fps": meta.get("fps"),
                "synthetic": bool(meta.get("synthetic")),
                "notes": meta.get("notes"),
                "recorded_at": meta.get("recorded_at"),
            }
        )
    return found


def resolve(name: str) -> Path:
    path = Path(name)
    if (path / "meta.json").exists():
        return path
    candidate = RECORDINGS_DIR / name
    if (candidate / "meta.json").exists():
        return candidate
    available = [r["name"] for r in list_recordings()]
    raise FileNotFoundError(
        f"no recording '{name}'. Available: {', '.join(available) if available else '(none)'}"
    )


def load_frames(name: str) -> tuple[MockCamera, list[np.ndarray]]:
    camera = MockCamera(resolve(name), loop=False, realtime=False)
    return camera, [f.depth_mm for f in camera.frames()]


def _surface(frames: list[np.ndarray], camera, config: Config):
    n = min(config.surface.calib_frames, len(frames))
    return build_surface_model(
        median_depth(frames[:n]),
        camera.intrinsics,
        config.surface,
        rng=np.random.default_rng(SURFACE_SEED),
    )


def evaluate(
    frames: list[np.ndarray],
    surface,
    touch: TouchConfig,
    tracker_config=None,
    expected: int | None = None,
    idle_fraction: float = 0.25,
) -> dict:
    """Run detection and tracking over a clip and summarise both failure modes.

    `idle_fraction` is the leading portion of the clip assumed to be untouched — that is
    where ghosts are counted. Confirmed contacts during it are the number that matters,
    since a single-frame blob absorbed by `confirm_frames` never reaches a client.
    """
    from .config import TrackerConfig

    tracker = Tracker(tracker_config or TrackerConfig(), touch)
    idle_upto = int(len(frames) * idle_fraction)

    raw_counts: list[int] = []
    ghost_blobs = 0
    ghost_x: list[float] = []
    confirmed_ghosts = 0
    downs = 0

    for index, frame in enumerate(frames):
        result = detect(frame, surface, touch)
        candidates = result.touches
        raw_counts.append(len(candidates))

        events = tracker.update(candidates, index / 30.0)
        new_contacts = sum(1 for e in events if e.phase == "down")
        downs += new_contacts

        if index < idle_upto:
            ghost_blobs += len(candidates)
            ghost_x.extend(c.cam_xy[0] for c in candidates)
            confirmed_ghosts += new_contacts

    pressing = [c for c in raw_counts[idle_upto:] if c > 0]
    width = surface.shape[1]

    summary = {
        "frames": len(frames),
        "idle_frames": idle_upto,
        "ghost_blobs": ghost_blobs,
        "ghost_blobs_per_idle_frame": round(ghost_blobs / idle_upto, 3) if idle_upto else None,
        "confirmed_ghost_contacts": confirmed_ghosts,
        "ids_issued": tracker._next_id - 1,
        "down_events": downs,
        "max_simultaneous": max(raw_counts) if raw_counts else 0,
        "mean_when_pressing": round(float(np.mean(pressing)), 2) if pressing else 0.0,
    }

    if ghost_x:
        # Where ghosts sit is more diagnostic than how many: the noise model predicts they
        # cluster at the far end of the wall, and uniform ghosts falsify it.
        summary["ghost_x_median_fraction"] = round(float(np.median(ghost_x)) / width, 3)

    if expected is not None:
        dropouts = sum(1 for c in raw_counts[idle_upto:] if 0 < c < expected)
        summary["expected_contacts"] = expected
        summary["dropout_frames"] = dropouts
        summary["frames_with_all_contacts"] = sum(
            1 for c in raw_counts[idle_upto:] if c >= expected
        )

    return summary


def replay(name: str, config: Config | None = None, expected: int | None = None) -> dict:
    """Run one recording through detection and tracking at the current settings."""
    config = config or Config.load()
    camera, frames = load_frames(name)
    surface = _surface(frames, camera, config)
    ok, health = surface.is_healthy(config.surface.min_coverage)

    return {
        "recording": name,
        "surface": {"healthy": ok, "summary": health},
        "threshold_mode": config.touch.threshold_mode,
        **evaluate(frames, surface, config.touch, config.tracker, expected),
    }


def sweep(
    name: str,
    grid: dict[str, Iterable],
    config: Config | None = None,
    expected: int | None = None,
    max_combinations: int = 60,
) -> dict:
    """Evaluate a grid of touch-config values against one recording.

    `grid` maps dotted paths under `touch` (e.g. "range_aware.k_noise", "t_max_mm") to
    lists of values. Every combination is scored against identical frames, so rows are
    directly comparable in a way that hand-editing config.yaml between runs never is.
    """
    config = config or Config.load()
    camera, frames = load_frames(name)
    surface = _surface(frames, camera, config)

    keys = list(grid)
    value_lists = [list(grid[k]) for k in keys]
    combinations = list(itertools.product(*value_lists))

    truncated = False
    if len(combinations) > max_combinations:
        # Say so rather than silently sampling: a caller who thinks they swept the whole
        # grid will read the winner as global when it isn't.
        truncated = True
        combinations = combinations[:max_combinations]

    rows = []
    for combo in combinations:
        touch = replace(config.touch)
        touch.range_aware = replace(config.touch.range_aware)
        touch.hover_band = replace(config.touch.hover_band)

        for dotted, value in zip(keys, combo):
            target = touch
            parts = dotted.split(".")
            for part in parts[:-1]:
                target = getattr(target, part)
            current = getattr(target, parts[-1])
            setattr(target, parts[-1], type(current)(value) if current is not None else value)

        # Threshold caches key on their own config values, but the surface object is
        # shared across rows -- evict so each row recomputes its own field.
        surface.__dict__.pop("_t_min_cache", None)
        surface.__dict__.pop("_area_scale_cache", None)

        result = evaluate(frames, surface, touch, config.tracker, expected)
        rows.append({"params": dict(zip(keys, combo)), **result})

    # Rank by the guarantee that actually matters first, then by keeping real contacts,
    # then by total IDs issued. That last key is not cosmetic: a row that issues more IDs
    # than there were fingers created pending tracks from marginal blobs which happened
    # not to confirm. Without it, rows tie on every other measure and fall back to grid
    # order, which silently reported a worse setting as the winner.
    ranked = sorted(
        rows,
        key=lambda r: (
            r["confirmed_ghost_contacts"],
            r["ghost_blobs"],
            -r.get("frames_with_all_contacts", 0),
            r["ids_issued"],
        ),
    )

    return {
        "recording": name,
        "combinations_evaluated": len(rows),
        "truncated": truncated,
        "truncated_note": (
            f"grid had more than max_combinations={max_combinations}; only the first "
            f"{len(rows)} were evaluated and the ranking is not over the whole grid"
            if truncated
            else None
        ),
        "ranked_by": (
            "confirmed_ghost_contacts, then ghost_blobs, then contact retention, "
            "then ids_issued (fewer spurious pending tracks)"
        ),
        "best": ranked[0] if ranked else None,
        "rows": rows,
        "caveat": (
            "A sweep optimises against one recording. Verify the winner on a clip with the "
            "opposite failure mode before adopting it -- a setting with zero ghosts on an "
            "empty wall may also reject real light contacts."
        ),
    }
