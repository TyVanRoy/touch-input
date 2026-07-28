"""Data contracts between pipeline stages.

These are the narrow interfaces that make the stages swappable, so keep them stable:
changing a field here ripples through capture, detection, tracking, mapping and every
output. Adding an optional field is cheap; renaming one is not.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np

Phase = Literal["down", "move", "up"]
CandidateKind = Literal["touch", "hover"]


@dataclass(slots=True)
class DepthFrame:
    """One frame of depth, already converted to millimetres.

    Zero means "no measurement here" -- a hole, not a surface at 0mm. Every consumer
    has to respect that distinction or holes read as objects pressed against the lens.
    """

    depth_mm: np.ndarray  # (H, W) float32, 0 = invalid
    timestamp: float      # seconds, time.perf_counter() at capture
    frame_idx: int

    @property
    def shape(self) -> tuple[int, int]:
        return self.depth_mm.shape  # type: ignore[return-value]


@dataclass(slots=True)
class Intrinsics:
    """Pinhole intrinsics for the depth stream, as reported by the SDK.

    Held as plain floats rather than an rs.intrinsics so recordings can carry them to
    machines with no camera attached.
    """

    width: int
    height: int
    fx: float
    fy: float
    ppx: float
    ppy: float
    # Stereo baseline in metres. Not a pinhole parameter, but it travels with the same
    # data and range-aware thresholding needs it: depth noise goes as z^2 / (fx *
    # baseline). Read from the device rather than assumed, since it differs across
    # D4xx models. None means the source did not report it.
    baseline_m: float | None = None

    def to_dict(self) -> dict:
        return {
            "width": self.width,
            "height": self.height,
            "fx": self.fx,
            "fy": self.fy,
            "ppx": self.ppx,
            "ppy": self.ppy,
            "baseline_m": self.baseline_m,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "Intrinsics":
        baseline = data.get("baseline_m")  # absent in recordings made before this existed
        return cls(
            width=int(data["width"]),
            height=int(data["height"]),
            fx=float(data["fx"]),
            fy=float(data["fy"]),
            ppx=float(data["ppx"]),
            ppy=float(data["ppy"]),
            baseline_m=float(baseline) if baseline is not None else None,
        )


@dataclass(slots=True)
class TouchCandidate:
    """A blob in the touch band, before it has any identity across frames."""

    cam_xy: tuple[float, float]  # pixel coords in the depth image
    depth_mm: float              # height above the surface, not distance from camera
    area_px: int
    kind: CandidateKind = "touch"


@dataclass(slots=True)
class Touch:
    """A tracked contact with a stable identity."""

    id: int
    phase: Phase
    cam_xy: tuple[float, float]
    surf_xy: tuple[float, float]  # normalized projector space, [0..1]
    pressure: float = 0.0         # 0..1 from position within the proximity band
    trail: list[tuple[float, float]] = field(default_factory=list)
