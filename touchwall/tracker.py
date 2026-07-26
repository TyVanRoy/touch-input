"""Identity and lifecycle: per-frame blobs become contacts that persist.

Detection answers "what is touching right now". This answers "is that the same finger as
last frame", which is what every client actually needs -- a stroke is only a stroke if the
points along it share an ID.

Three mechanisms, each earning its place:

  confirmation  A new blob must survive `confirm_frames` frames before it emits `down`.
                Kills one-frame speckle that survived the morphological open.
  smoothing     One-Euro filter on position. Removes jitter at rest without adding the
                lag a plain low-pass would.
  coasting      A track that loses its blob stays alive briefly with its position held.
                If a blob reappears nearby it is silently re-linked, so a hand passing
                over another hand does not break the stroke underneath.

Everything is greedy nearest-neighbour. For twenty contacts that is a few hundred
distance comparisons, and it runs in well under a millisecond.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum

from .config import OneEuroConfig, TouchConfig, TrackerConfig
from .types import Touch, TouchCandidate

TRAIL_LENGTH = 32


class TrackState(Enum):
    PENDING = "pending"    # seen, but not yet confirmed enough to announce
    ACTIVE = "active"      # confirmed and currently matched
    COASTING = "coasting"  # confirmed but momentarily lost


class _LowPass:
    """Exponential smoother that reports whether it has any history yet."""

    __slots__ = ("value", "initialized")

    def __init__(self) -> None:
        self.value = 0.0
        self.initialized = False

    def apply(self, x: float, alpha: float) -> float:
        self.value = x if not self.initialized else alpha * x + (1 - alpha) * self.value
        self.initialized = True
        return self.value


class OneEuroFilter:
    """One-Euro filter: adaptive low-pass whose cutoff rises with speed.

    The trade-off a fixed low-pass cannot escape is jitter at rest versus lag in motion.
    One-Euro sidesteps it by filtering hard when the finger is nearly still and barely at
    all when it is moving fast, which is exactly what feels right under a fingertip.
    """

    def __init__(self, min_cutoff: float = 1.0, beta: float = 0.007, d_cutoff: float = 1.0) -> None:
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff

        self._x = _LowPass()
        self._dx = _LowPass()
        self._last_time: float | None = None

    @staticmethod
    def _alpha(cutoff: float, dt: float) -> float:
        tau = 1.0 / (2.0 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def apply(self, x: float, timestamp: float) -> float:
        if self._last_time is None:
            self._last_time = timestamp
            self._x.apply(x, 1.0)
            return x

        dt = timestamp - self._last_time
        self._last_time = timestamp
        if dt <= 0:
            # Duplicate or out-of-order timestamp: hold rather than divide by zero.
            return self._x.value

        previous = self._x.value
        derivative = (x - previous) / dt
        smoothed_derivative = self._dx.apply(derivative, self._alpha(self.d_cutoff, dt))

        cutoff = self.min_cutoff + self.beta * abs(smoothed_derivative)
        return self._x.apply(x, self._alpha(cutoff, dt))


@dataclass
class Track:
    """One contact's state across frames."""

    id: int
    cam_xy: tuple[float, float]   # smoothed; what clients see
    raw_xy: tuple[float, float]   # last raw measurement; what matching uses
    height_mm: float
    area_px: int
    state: TrackState
    phase: str = "down"   # what this contact's most recent event was
    hits: int = 1
    last_seen: float = 0.0
    velocity: tuple[float, float] = (0.0, 0.0)
    trail: list[tuple[float, float]] = field(default_factory=list)
    _fx: OneEuroFilter | None = None
    _fy: OneEuroFilter | None = None

    def smooth(self, x: float, y: float, timestamp: float, config: OneEuroConfig) -> tuple[float, float]:
        if self._fx is None or self._fy is None:
            self._fx = OneEuroFilter(config.min_cutoff, config.beta)
            self._fy = OneEuroFilter(config.min_cutoff, config.beta)
        return self._fx.apply(x, timestamp), self._fy.apply(y, timestamp)


def _distance(a: tuple[float, float], b: tuple[float, float]) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


class Tracker:
    """Turns a stream of unlabelled candidates into touches with stable identities."""

    def __init__(
        self,
        config: TrackerConfig,
        touch_config: TouchConfig | None = None,
        pressure_fn=None,
    ) -> None:
        self.config = config
        self.touch_config = touch_config or TouchConfig()
        # How a candidate's measured depth becomes 0..1. The rigid rig reads position
        # within the touch band; the membrane rig reads dent depth, which runs the other
        # way -- deeper means harder. Injected rather than branched on rig type here,
        # because the tracker has no business knowing what kind of surface it is watching.
        self._pressure_fn = pressure_fn or self._band_pressure
        self.tracks: list[Track] = []
        self._next_id = 1

    # -- matching -------------------------------------------------------------------

    def _match(
        self, candidates: list[TouchCandidate]
    ) -> tuple[dict[int, int], set[int], set[int]]:
        """Greedy closest-first assignment of candidates to tracks.

        Greedy rather than optimal (Hungarian): with contacts that are physically
        fingers, genuine ambiguity is rare, and closest-first resolves the common case
        identically for a fraction of the cost and complexity.

        Coasting tracks get the larger `recover_px` radius -- a track that was lost has
        probably moved further than one tracked continuously.

        Distances are measured from `raw_xy`, the last *unsmoothed* measurement, never
        from the smoothed output position. One-Euro deliberately lags a fast-moving
        contact -- around 18px at 600px/s with the default settings -- and matching
        against the lagged position eats most of the 40px budget before the finger has
        moved at all. Two fingers crossing then get matched to each other's blobs, or
        dropped and re-created as new IDs mid-stroke. Smoothing is for output; matching
        uses measurements.
        """
        pairs: list[tuple[float, int, int]] = []
        for track_index, track in enumerate(self.tracks):
            radius = (
                self.config.recover_px
                if track.state is TrackState.COASTING
                else self.config.match_px
            )
            for candidate_index, candidate in enumerate(candidates):
                distance = _distance(track.raw_xy, candidate.cam_xy)
                if distance <= radius:
                    pairs.append((distance, track_index, candidate_index))

        pairs.sort()

        assignments: dict[int, int] = {}
        used_tracks: set[int] = set()
        used_candidates: set[int] = set()

        for _, track_index, candidate_index in pairs:
            if track_index in used_tracks or candidate_index in used_candidates:
                continue
            assignments[track_index] = candidate_index
            used_tracks.add(track_index)
            used_candidates.add(candidate_index)

        unmatched_tracks = set(range(len(self.tracks))) - used_tracks
        unmatched_candidates = set(range(len(candidates))) - used_candidates
        return assignments, unmatched_tracks, unmatched_candidates

    # -- per frame ------------------------------------------------------------------

    def update(self, candidates: list[TouchCandidate], timestamp: float) -> list[Touch]:
        """Advance every track by one frame and return the events to broadcast."""
        touches: list[Touch] = []
        assignments, unmatched_tracks, unmatched_candidates = self._match(candidates)

        for track_index, candidate_index in assignments.items():
            track = self.tracks[track_index]
            candidate = candidates[candidate_index]
            touch = self._advance_matched(track, candidate, timestamp)
            if touch is not None:
                touches.append(touch)

        surviving: list[Track] = []
        for track_index in unmatched_tracks:
            track = self.tracks[track_index]
            touch, keep = self._advance_unmatched(track, timestamp)
            if touch is not None:
                touches.append(touch)
            if keep:
                surviving.append(track)

        # Keep matched tracks and survivors; dropped ones simply fall out here.
        self.tracks = [self.tracks[i] for i in sorted(assignments)] + surviving

        for candidate_index in unmatched_candidates:
            self.tracks.append(self._new_track(candidates[candidate_index], timestamp))

        return touches

    def _advance_matched(
        self, track: Track, candidate: TouchCandidate, timestamp: float
    ) -> Touch | None:
        previous_raw = track.raw_xy
        x, y = track.smooth(*candidate.cam_xy, timestamp, self.config.one_euro)

        dt = timestamp - track.last_seen
        if dt > 0:
            # From raw positions: velocity drives coast extrapolation, and extrapolating
            # from a lagged estimate would compound the lag.
            track.velocity = (
                (candidate.cam_xy[0] - previous_raw[0]) / dt,
                (candidate.cam_xy[1] - previous_raw[1]) / dt,
            )

        track.raw_xy = candidate.cam_xy
        track.cam_xy = (x, y)
        track.height_mm = candidate.depth_mm
        track.area_px = candidate.area_px
        track.last_seen = timestamp
        track.hits += 1
        track.trail.append((x, y))
        if len(track.trail) > TRAIL_LENGTH:
            track.trail.pop(0)

        if track.state is TrackState.PENDING:
            if track.hits < self.touch_config.confirm_frames:
                return None  # still proving itself; nothing announced yet
            track.state = TrackState.ACTIVE
            track.phase = "down"
            return self._touch(track, "down")

        # A coasting track that finds a blob again was never really gone: resume as a
        # move, with no down/up pair, so the client's stroke stays unbroken.
        track.state = TrackState.ACTIVE
        track.phase = "move"
        return self._touch(track, "move")

    def _advance_unmatched(self, track: Track, timestamp: float) -> tuple[Touch | None, bool]:
        """Returns (event, keep_alive)."""
        if track.state is TrackState.PENDING:
            # Never confirmed, so nothing was ever announced. Drop it silently -- this is
            # the speckle that `confirm_frames` exists to absorb.
            return None, False

        if track.state is TrackState.ACTIVE:
            track.state = TrackState.COASTING
            track.phase = "move"  # to a client a coasting contact is simply still there

        elapsed_ms = (timestamp - track.last_seen) * 1000.0
        if elapsed_ms > self.config.coast_ms:
            track.phase = "up"
            return self._touch(track, "up"), False

        if self.config.coast_extrapolate:
            # Carry on at the last known velocity. Better through fast occlusions,
            # worse if the finger actually stopped -- hence config, defaulting off.
            # Both positions advance: raw_xy so re-linking looks where the finger should
            # now be, cam_xy so the debug view and clients see the same guess.
            dt = timestamp - track.last_seen
            step = (track.velocity[0] * dt, track.velocity[1] * dt)
            track.cam_xy = (track.cam_xy[0] + step[0], track.cam_xy[1] + step[1])
            track.raw_xy = (track.raw_xy[0] + step[0], track.raw_xy[1] + step[1])

        return None, True

    def _new_track(self, candidate: TouchCandidate, timestamp: float) -> Track:
        track = Track(
            id=self._next_id,
            cam_xy=candidate.cam_xy,
            raw_xy=candidate.cam_xy,
            height_mm=candidate.depth_mm,
            area_px=candidate.area_px,
            state=TrackState.PENDING,
            last_seen=timestamp,
            trail=[candidate.cam_xy],
        )
        # IDs are never recycled within a session: a client holding onto an old ID must
        # never have it silently refer to a different finger.
        self._next_id += 1
        return track

    def _touch(self, track: Track, phase: str) -> Touch:
        return Touch(
            id=track.id,
            phase=phase,  # type: ignore[arg-type]
            cam_xy=track.cam_xy,
            surf_xy=(0.0, 0.0),  # filled in by the mapping stage
            pressure=self._pressure(track.height_mm),
            trail=list(track.trail),
        )

    def _pressure(self, height_mm: float) -> float:
        return self._pressure_fn(height_mm)

    def _band_pressure(self, height_mm: float) -> float:
        """Position within the touch band, as 0..1.

        Not force -- a rigid surface and a depth camera cannot measure that. It is how
        deep into the band the contact sits, which behaves enough like pressure to drive
        stroke width. The membrane rig can do better, because there the dent depth is a
        real physical quantity.
        """
        low, high = self.touch_config.t_min_mm, self.touch_config.t_max_mm
        span = max(high - low, 1e-3)
        return float(min(max(1.0 - (height_mm - low) / span, 0.0), 1.0))

    # -- introspection --------------------------------------------------------------

    @property
    def active_tracks(self) -> list[Track]:
        """Tracks worth drawing: confirmed, whether currently matched or coasting."""
        return [t for t in self.tracks if t.state is not TrackState.PENDING]

    def current_touches(self) -> list[Touch]:
        """Every contact that exists right now, as a full snapshot.

        Distinct from what `update` returns. `update` reports what *changed* this frame;
        this reports what *is*. Outputs need the latter -- TUIO's alive message must list
        every live contact each frame, and a coasting contact that vanished from the wire
        would flicker off and back on in every client.
        """
        return [self._touch(track, track.phase) for track in self.active_tracks]

    def reset(self) -> None:
        """Drop all state. Used when the surface model changes underneath us."""
        self.tracks.clear()
