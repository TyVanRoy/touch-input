"""Touch candidate detection.

Once the surface model exists, finding touches is subtraction and blob-finding: anything
sitting in a thin shell just in front of the surface is a finger pressing on it. Pure
NumPy and OpenCV, no per-pixel Python, so the whole stage costs a couple of milliseconds.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from .calibration.plane import SurfaceModel
from .config import TouchConfig
from .types import CandidateKind, TouchCandidate

# Kills isolated speckle without eroding a fingertip, which is only ~10px across at
# working distance.
_OPEN_KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))


@dataclass
class DetectionResult:
    """Candidates plus the intermediate arrays, which the debug view needs to show the
    operator *why* it detected what it did."""

    candidates: list[TouchCandidate] = field(default_factory=list)
    height_mm: np.ndarray | None = None   # (H, W) mm in front of the surface
    touch_mask: np.ndarray | None = None  # (H, W) uint8, pixels inside the touch band
    hover_mask: np.ndarray | None = None
    rejected: int = 0                     # blobs dropped by the area/border filters

    @property
    def touches(self) -> list[TouchCandidate]:
        return [c for c in self.candidates if c.kind == "touch"]

    @property
    def hovers(self) -> list[TouchCandidate]:
        return [c for c in self.candidates if c.kind == "hover"]


def height_above_surface(depth_mm: np.ndarray, surface: SurfaceModel) -> tuple[np.ndarray, np.ndarray]:
    """How far in front of the expected surface each pixel is, and where that's meaningful.

    Positive means closer to the camera than the surface -- something in front of the wall.
    Pixels with no depth reading are excluded rather than treated as zero: a hole reads as
    depth 0, which would otherwise look like an object jammed against the lens.
    """
    valid = (depth_mm > 0) & surface.valid

    # Subtract unconditionally, then zero the invalid pixels by multiplying through the
    # mask. Both are meaningfully faster than a `where=`-masked subtract or boolean
    # fancy-indexing, and this runs on every frame.
    height = surface.d_surf - depth_mm
    height *= valid

    return height, valid


def _band_mask(height: np.ndarray, valid: np.ndarray, lo: float, hi: float) -> np.ndarray:
    """Pixels sitting in a shell between lo and hi millimetres in front of the surface.

    Returned as uint8 rather than bool: OpenCV wants uint8, and this array feeds straight
    into morphology and connected components without a conversion in the hot path.
    """
    mask = ((height > lo) & (height < hi) & valid).view(np.uint8)
    return cv2.morphologyEx(mask, cv2.MORPH_OPEN, _OPEN_KERNEL)


def _extract_candidates(
    mask: np.ndarray,
    height: np.ndarray,
    config: TouchConfig,
    border_ring: np.ndarray,
    kind: CandidateKind,
) -> tuple[list[TouchCandidate], int]:
    n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)

    candidates: list[TouchCandidate] = []
    rejected = 0

    for label in range(1, n_labels):  # 0 is the background
        area = int(stats[label, cv2.CC_STAT_AREA])
        if area < config.area_min_px or area > config.area_max_px:
            rejected += 1
            continue

        x = stats[label, cv2.CC_STAT_LEFT]
        y = stats[label, cv2.CC_STAT_TOP]
        w = stats[label, cv2.CC_STAT_WIDTH]
        h = stats[label, cv2.CC_STAT_HEIGHT]

        # Work inside the bounding box rather than scanning the full frame per blob.
        window = labels[y : y + h, x : x + w] == label

        if config.reject_border and np.any(window & border_ring[y : y + h, x : x + w]):
            rejected += 1
            continue

        rows, cols = np.nonzero(window)
        heights = height[y : y + h, x : x + w][rows, cols]

        # The contact point is the part of the blob closest to the surface, not the middle
        # of it. Viewed obliquely a finger smears along the view axis, so the plain
        # centroid sits somewhere up the finger; the lowest quartile stays on the tip.
        cutoff = np.quantile(heights, 0.25)
        tip = heights <= cutoff
        if not np.any(tip):  # every pixel identical; the whole blob is the tip
            tip = np.ones_like(heights, dtype=bool)

        cam_x = float(np.mean(cols[tip])) + x
        cam_y = float(np.mean(rows[tip])) + y

        candidates.append(
            TouchCandidate(
                cam_xy=(cam_x, cam_y),
                depth_mm=float(np.median(heights[tip])),
                area_px=area,
                kind=kind,
            )
        )

    return candidates, rejected


def detect(
    depth_mm: np.ndarray,
    surface: SurfaceModel,
    config: TouchConfig,
) -> DetectionResult:
    """Find every fingertip in contact with the surface this frame.

    No identity and no history: this stage answers "what is touching right now", and the
    tracker is what turns a sequence of these into contacts with IDs.
    """
    height, valid = height_above_surface(depth_mm, surface)

    if surface.roi_mask is not None:
        valid = valid & surface.roi_mask

    ring = surface.border_ring

    touch_mask = _band_mask(height, valid, config.t_min_mm, config.t_max_mm)
    candidates, rejected = _extract_candidates(touch_mask, height, config, ring, "touch")

    hover_mask = None
    if config.hover_band.enabled:
        hover_mask = _band_mask(
            height, valid, config.hover_band.min_mm, config.hover_band.max_mm
        )
        hover_candidates, hover_rejected = _extract_candidates(
            hover_mask, height, config, ring, "hover"
        )
        candidates.extend(hover_candidates)
        rejected += hover_rejected

    return DetectionResult(
        candidates=candidates,
        height_mm=height,
        touch_mask=touch_mask,
        hover_mask=hover_mask,
        rejected=rejected,
    )
