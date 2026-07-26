"""Touch candidate detection.

Once the surface model exists, finding touches is subtraction and blob-finding: anything
sitting in a thin shell just in front of the surface is a finger pressing on it. Pure
NumPy and OpenCV, no per-pixel Python, so the whole stage costs a couple of milliseconds.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from .calibration.base import Surface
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


def height_above_surface(depth_mm: np.ndarray, surface: Surface) -> tuple[np.ndarray, np.ndarray]:
    """How far in front of the surface each pixel is, and where that's meaningful.

    Delegates to the surface model, which is what makes detection indifferent to whether
    it is looking at a rigid wall, a curved prop, or a deforming membrane.
    """
    return surface.height_field(depth_mm)


def depth_noise_mm(surface: Surface, config: TouchConfig) -> np.ndarray | None:
    """Expected stereo depth noise at every pixel, in millimetres.

        sigma_z(z) = z^2 * subpixel_err / (fx * baseline)

    Error grows with the square of range, so on a 3x2m wall viewed from the top the
    bottom corners are roughly eight times noisier than the top edge. fx and the baseline
    come from the device; only the baseline falls back to an assumption, and only when the
    source did not report one (older recordings).

    Returns None if the range cannot be modelled, which makes the caller fall back to
    scalar thresholds rather than silently inventing a noise field.
    """
    intrinsics = getattr(surface, "intrinsics", None)
    d_surf = getattr(surface, "d_surf", None)
    if intrinsics is None or d_surf is None or not intrinsics.fx:
        return None

    ra = config.range_aware
    baseline_m = intrinsics.baseline_m or ra.assumed_baseline_m
    if baseline_m <= 0:
        return None

    z_m = d_surf / 1000.0
    sigma_mm = (z_m**2) * ra.subpixel_err_px / (intrinsics.fx * baseline_m) * 1000.0

    # The temporal filter roughly halves frame-to-frame noise; the model above describes
    # the raw signal, and detection sees the filtered one.
    return sigma_mm * ra.temporal_gain


def t_min_field(surface: Surface, config: TouchConfig) -> np.ndarray | float:
    """The touch-band floor -- a scalar, or a per-pixel array in range_aware mode.

    Cached on the surface against the config values that produced it, so live config
    edits take effect but the array is not rebuilt every frame.
    """
    if config.threshold_mode != "range_aware":
        return config.t_min_mm

    ra = config.range_aware
    key = (
        ra.k_noise, ra.t_min_floor, ra.t_min_ceiling,
        ra.subpixel_err_px, ra.temporal_gain, ra.assumed_baseline_m,
    )
    cached = getattr(surface, "_t_min_cache", None)
    if cached is not None and cached[0] == key:
        return cached[1]

    sigma = depth_noise_mm(surface, config)
    if sigma is None:
        return config.t_min_mm

    field = np.clip(ra.k_noise * sigma, ra.t_min_floor, ra.t_min_ceiling).astype(np.float32)
    try:
        surface._t_min_cache = (key, field)  # type: ignore[attr-defined]
    except AttributeError:
        pass  # a slotted surface implementation; recompute each frame rather than fail
    return field


def area_scale_field(surface: Surface, config: TouchConfig) -> np.ndarray | None:
    """Per-pixel multiplier for the area window, or None if not scaling.

    A fingertip's blob covers pixels in proportion to 1/z^2, so the same finger is several
    times larger in pixels at the near edge of the wall than at the far corners. A fixed
    area window wide enough to accept both is necessarily over-permissive at each.
    """
    if config.threshold_mode != "range_aware" or not config.range_aware.scale_area:
        return None

    d_surf = getattr(surface, "d_surf", None)
    if d_surf is None:
        return None

    cached = getattr(surface, "_area_scale_cache", None)
    key = config.range_aware.area_ref_mm
    if cached is not None and cached[0] == key:
        return cached[1]

    with np.errstate(divide="ignore", invalid="ignore"):
        scale = (key / d_surf) ** 2
    # Pixels with no surface estimate get a neutral scale rather than infinity.
    scale = np.where(np.isfinite(scale) & (d_surf > 0), scale, 1.0).astype(np.float32)

    try:
        surface._area_scale_cache = (key, scale)  # type: ignore[attr-defined]
    except AttributeError:
        pass
    return scale


def _band_mask(height: np.ndarray, valid: np.ndarray, lo, hi) -> np.ndarray:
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
    area_scale: np.ndarray | None = None,
) -> tuple[list[TouchCandidate], int]:
    n_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)

    candidates: list[TouchCandidate] = []
    rejected = 0
    frame_h, frame_w = mask.shape

    for label in range(1, n_labels):  # 0 is the background
        area = int(stats[label, cv2.CC_STAT_AREA])

        area_min, area_max = config.area_min_px, config.area_max_px
        if area_scale is not None:
            # Evaluate the scale where the blob actually is: the same finger subtends
            # very different pixel counts at the near and far edges of the wall.
            cx = int(np.clip(centroids[label][0], 0, frame_w - 1))
            cy = int(np.clip(centroids[label][1], 0, frame_h - 1))
            local = float(area_scale[cy, cx])
            area_min, area_max = area_min * local, area_max * local

        if area < area_min or area > area_max:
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
    surface: Surface,
    config: TouchConfig,
) -> DetectionResult:
    """Find every fingertip in contact with the surface this frame.

    No identity and no history: this stage answers "what is touching right now", and the
    tracker is what turns a sequence of these into contacts with IDs.
    """
    height, valid = surface.height_field(depth_mm)
    ring = surface.border_ring

    # Scalar in the default mode; a per-pixel array when thresholds follow the range.
    t_min = t_min_field(surface, config)
    area_scale = area_scale_field(surface, config)

    touch_mask = _band_mask(height, valid, t_min, config.t_max_mm)
    candidates, rejected = _extract_candidates(
        touch_mask, height, config, ring, "touch", area_scale
    )

    hover_mask = None
    if config.hover_band.enabled:
        hover_mask = _band_mask(
            height, valid, config.hover_band.min_mm, config.hover_band.max_mm
        )
        hover_candidates, hover_rejected = _extract_candidates(
            hover_mask, height, config, ring, "hover", area_scale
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
