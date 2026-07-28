"""The seam between "what the surface is" and "what is touching it".

`detection.py` consumes a **height field** -- millimetres in front of the surface, per
pixel -- and must not know how that field was produced. That is what lets genuinely
different sensing modalities share one pipeline:

  PlaneSurface     a rigid wall viewed obliquely; height is a plane subtraction.
  SnapshotSurface  the same, without assuming flatness. For curved or irregular surfaces.
  MembraneSurface  (not built) stretched fabric viewed face-on from behind, where a touch
                   is a *deformation* rather than an object in front. Its height field is
                   spatially high-passed, because bass makes the whole membrane breathe
                   and a fingertip dent is separable from that by spatial frequency, not
                   by time. See docs/touch-input-pipeline-addendum-v1.1.md section 4.

Keeping this a protocol rather than a base class means implementations owe nothing but the
methods; each keeps its own calibration and persistence.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

import numpy as np


@runtime_checkable
class Surface(Protocol):
    """A calibrated model of what the camera sees with nothing in front of it."""

    @property
    def shape(self) -> tuple[int, int]:
        """(height, width) of the field this surface produces."""
        ...

    @property
    def roi_mask(self) -> np.ndarray | None:
        """Boolean mask of the region the operator cares about, or None for the whole frame."""
        ...

    @property
    def border_ring(self) -> np.ndarray:
        """One-pixel rim of the usable region.

        Detection rejects blobs touching it: an arm entering frame from outside, rather
        than a fingertip surrounded by surface.
        """
        ...

    def height_field(self, depth_mm: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Millimetres in front of the surface, and where that number is meaningful.

        Positive means closer to the camera than the surface. Pixels with no depth
        reading must be excluded via the validity mask rather than left as zero: a hole
        reads as depth 0, which would otherwise look like an object against the lens.
        """
        ...

    def is_healthy(self, min_coverage: float, max_rms_mm: float = 8.0) -> tuple[bool, str]:
        """Whether to trust this model, and a line the operator can read."""
        ...
