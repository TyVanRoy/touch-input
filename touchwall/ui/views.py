"""Rendering for the two things the operator ever needs to look at.

The controller view is the field tool: it has to make it obvious *why* the pipeline is
detecting what it is, so that a bad plane fit, a wrong ROI or a mistuned band is visible
at a glance rather than deduced from behaviour.

The surface view is the output: normalized [0..1] projector space, which the projector
will eventually display and which right now lives in a panel on the laptop.
"""

from __future__ import annotations

from functools import lru_cache

import cv2
import numpy as np

from ..calibration.plane import SurfaceModel
from ..detection import DetectionResult
from ..types import TouchCandidate

# BGR, since that is what OpenCV wants.
WHITE = (255, 255, 255)
DIM = (150, 150, 150)
YELLOW = (0, 255, 255)
GREEN = (80, 255, 80)
RED = (60, 60, 255)
BLUE = (255, 180, 60)
MAGENTA = (200, 60, 255)
PANEL_BG = (28, 24, 22)

FONT = cv2.FONT_HERSHEY_SIMPLEX

COLORMAPS = {
    "jet": cv2.COLORMAP_JET,
    "turbo": cv2.COLORMAP_TURBO,
    "viridis": cv2.COLORMAP_VIRIDIS,
    "inferno": cv2.COLORMAP_INFERNO,
    "bone": cv2.COLORMAP_BONE,
}

# Distinct hues for touch identities, reused cyclically.
TOUCH_COLORS = [
    (80, 255, 80), (255, 180, 60), (200, 60, 255), (60, 220, 255),
    (255, 120, 200), (120, 255, 220), (100, 160, 255), (220, 255, 120),
]


def touch_color(index: int) -> tuple[int, int, int]:
    return TOUCH_COLORS[index % len(TOUCH_COLORS)]


# -- depth / height imagery ----------------------------------------------------------


def colorize_depth(
    depth_mm: np.ndarray,
    colormap: str = "jet",
    near_mm: float | None = None,
    far_mm: float | None = None,
) -> np.ndarray:
    """Depth as a colour image, with holes rendered black.

    The near/far window is derived from the frame itself when not given, so the image
    stays readable whether the camera is 1m or 4m from the wall.
    """
    valid = depth_mm > 0
    if not np.any(valid):
        return np.zeros((*depth_mm.shape, 3), dtype=np.uint8)

    if near_mm is None or far_mm is None:
        near_mm, far_mm = np.percentile(depth_mm[valid], [2, 98])
    span = max(float(far_mm) - float(near_mm), 1.0)

    normalized = np.clip((depth_mm - near_mm) / span, 0.0, 1.0)
    image = cv2.applyColorMap(
        (normalized * 255).astype(np.uint8), COLORMAPS.get(colormap, cv2.COLORMAP_JET)
    )
    image[~valid] = 0
    return image


# The height view is quantized through a lookup table rather than colourized by boolean
# region. Masked fancy-indexing over 400k pixels, three regions per frame, cost ~26ms; one
# LUT take costs about two. The window is generous at both ends so nothing clips visibly.
_HEIGHT_LUT_MIN_MM = -30.0
_HEIGHT_LUT_MAX_MM = 220.0


@lru_cache(maxsize=8)
def _height_lut(key: tuple[float, float]) -> np.ndarray:
    """256-entry BGR ramp for the height view, cached per threshold pair."""
    t_min, t_max = key
    heights = np.linspace(_HEIGHT_LUT_MIN_MM, _HEIGHT_LUT_MAX_MM, 256, dtype=np.float32)
    lut = np.zeros((256, 3), dtype=np.uint8)

    # At or below the surface: near-black. Not interesting, and it is most of the frame.
    lut[heights <= t_min] = (35, 30, 28)

    # In the touch band: ramped, so you can see where within the band a contact sits.
    in_band = (heights > t_min) & (heights < t_max)
    if np.any(in_band):
        position = (heights[in_band] - t_min) / max(t_max - t_min, 1e-3)
        lut[in_band] = cv2.applyColorMap(
            (position * 255).astype(np.uint8).reshape(-1, 1), cv2.COLORMAP_AUTUMN
        ).reshape(-1, 3)

    # Above the band: hovering hands, arms, bodies. Cool and dim, present but secondary.
    above = heights >= t_max
    if np.any(above):
        far = np.clip((heights[above] - t_max) / 300.0, 0, 1)
        lut[above] = np.stack(
            [90 + 100 * far, 60 + 40 * far, 40 + 20 * far], axis=-1
        ).astype(np.uint8)

    # Shaped for cv2.LUT, which maps each channel of a 3-channel source through its own
    # column. Applying it that way is ~7x faster than numpy's lut[index] gather and
    # produces bit-identical output.
    return lut.reshape(256, 1, 3)


def _lut_key(t_min: float, t_max: float) -> tuple[float, float]:
    """Round so that float drift in the config cannot defeat the cache."""
    return (round(float(t_min), 3), round(float(t_max), 3))


def colorize_height(height_mm: np.ndarray, t_min: float, t_max: float) -> np.ndarray:
    """Height above the surface, banded so the touch shell is unmistakable.

    This is usually the more useful view when tuning: it shows directly what the
    thresholds are cutting, instead of leaving you to infer it from the raw depth.
    """
    span = _HEIGHT_LUT_MAX_MM - _HEIGHT_LUT_MIN_MM
    index = np.clip(
        (height_mm - _HEIGHT_LUT_MIN_MM) * (255.0 / span), 0, 255
    ).astype(np.uint8)
    return cv2.LUT(cv2.cvtColor(index, cv2.COLOR_GRAY2BGR), _height_lut(_lut_key(t_min, t_max)))


def overlay_mask(image: np.ndarray, mask: np.ndarray, color=MAGENTA, alpha: float = 0.45) -> np.ndarray:
    """Tint the pixels a mask selects, without hiding what is underneath.

    Blends the whole image and then copies back only under the mask. Counterintuitively
    that beats blending just the selected pixels: boolean fancy-indexing has to gather and
    scatter, while addWeighted and copyTo run straight down contiguous memory.
    """
    if mask is None:
        return image

    mask_u8 = mask if mask.dtype == np.uint8 else mask.astype(np.uint8)
    if not mask_u8.any():
        return image

    tinted = cv2.addWeighted(image, 1.0 - alpha, _solid(image.shape, color), alpha, 0.0)
    cv2.copyTo(tinted, mask_u8, image)
    return image


@lru_cache(maxsize=16)
def _solid_cached(shape: tuple[int, int, int], color: tuple[int, int, int]) -> np.ndarray:
    return np.full(shape, color, dtype=np.uint8)


def _solid(shape, color) -> np.ndarray:
    return _solid_cached(tuple(shape), tuple(color))


def dim_outside(image: np.ndarray, roi_mask: np.ndarray | None, factor: float = 0.35) -> np.ndarray:
    """Darken everything outside the ROI, so a wrong ROI looks wrong.

    Same trick as overlay_mask, and for the same reason: scaling the whole image then
    copying back under a mask is several times faster than indexing the region.
    """
    if roi_mask is None:
        return image

    outside = (~roi_mask).astype(np.uint8) if roi_mask.dtype == bool else (roi_mask == 0).astype(np.uint8)
    dimmed = cv2.convertScaleAbs(image, alpha=factor, beta=0.0)
    cv2.copyTo(dimmed, outside, image)
    return image


# -- overlays ------------------------------------------------------------------------


def draw_roi(image: np.ndarray, polygon, closed: bool = True, color=YELLOW) -> np.ndarray:
    if polygon is None or len(polygon) == 0:
        return image
    points = np.asarray(polygon, dtype=np.int32).reshape(-1, 2)

    if len(points) > 1:
        cv2.polylines(image, [points], closed, color, 1, cv2.LINE_AA)
    for i, (x, y) in enumerate(points):
        cv2.circle(image, (int(x), int(y)), 4, color, -1, cv2.LINE_AA)
        cv2.putText(image, str(i + 1), (int(x) + 7, int(y) - 5), FONT, 0.4, color, 1, cv2.LINE_AA)
    return image


def draw_candidates(
    image: np.ndarray, candidates: list[TouchCandidate], dim: bool = False
) -> np.ndarray:
    """Mark each raw detection with its contact point, extent and height.

    With the tracker running these are drawn dim and unlabelled underneath the tracks:
    the useful signal then is the *difference* between them -- a candidate with no track
    on it is a contact the tracker is failing to pick up.
    """
    for i, candidate in enumerate(candidates):
        x, y = int(round(candidate.cam_xy[0])), int(round(candidate.cam_xy[1]))
        color = DIM if dim else (BLUE if candidate.kind == "hover" else touch_color(i))

        # Radius from area, so an implausibly large blob is visibly large.
        radius = int(np.clip(np.sqrt(candidate.area_px / np.pi), 4, 40))
        cv2.circle(image, (x, y), radius, color, 1, cv2.LINE_AA)

        if dim:
            continue

        cv2.drawMarker(image, (x, y), color, cv2.MARKER_CROSS, 11, 1, cv2.LINE_AA)
        cv2.putText(
            image,
            f"{candidate.depth_mm:.0f}mm {candidate.area_px}px",
            (x + radius + 4, y + 4),
            FONT,
            0.36,
            color,
            1,
            cv2.LINE_AA,
        )
    return image


def draw_tracks(image: np.ndarray, tracks: list) -> np.ndarray:
    """Draw confirmed contacts: identity, trail, and whether they are coasting.

    Colour is keyed to the track ID rather than to position in the list, so a contact
    keeps its colour for its whole life and an ID swap is immediately visible.
    """
    from ..tracker import TrackState

    for track in tracks:
        color = touch_color(track.id)
        coasting = track.state is TrackState.COASTING

        if len(track.trail) > 1:
            points = np.asarray(track.trail, dtype=np.int32).reshape(-1, 1, 2)
            cv2.polylines(image, [points], False, color, 1, cv2.LINE_AA)

        x, y = int(round(track.cam_xy[0])), int(round(track.cam_xy[1]))
        radius = int(np.clip(np.sqrt(max(track.area_px, 1) / np.pi), 5, 40))

        # A coasting contact is drawn hollow and dashed-thin: it is the tracker's guess,
        # not a measurement, and the operator should be able to tell at a glance.
        cv2.circle(image, (x, y), radius, color, 1 if coasting else 2, cv2.LINE_AA)
        cv2.drawMarker(image, (x, y), color, cv2.MARKER_CROSS, 13, 1, cv2.LINE_AA)

        label = f"#{track.id}" + (" coast" if coasting else "")
        cv2.putText(
            image, label, (x + radius + 5, y - 4), FONT, 0.44, color, 1, cv2.LINE_AA
        )
    return image


def draw_text_panel(
    image: np.ndarray,
    lines: list[tuple[str, tuple[int, int, int]]],
    origin: tuple[int, int] = (10, 10),
    width: int = 330,
    alpha: float = 0.72,
) -> np.ndarray:
    """A readable block of status text over arbitrary imagery."""
    if not lines:
        return image

    x, y = origin
    line_height = 19
    height = line_height * len(lines) + 14

    x2 = min(x + width, image.shape[1])
    y2 = min(y + height, image.shape[0])
    panel = image[y:y2, x:x2].astype(np.float32)
    image[y:y2, x:x2] = (panel * (1 - alpha) + np.array(PANEL_BG, np.float32) * alpha).astype(np.uint8)

    for i, (text, color) in enumerate(lines):
        cv2.putText(
            image, text, (x + 9, y + 20 + i * line_height), FONT, 0.44, color, 1, cv2.LINE_AA
        )
    return image


# -- the two views -------------------------------------------------------------------


def render_controller(
    depth_mm: np.ndarray,
    detection: DetectionResult | None,
    surface: SurfaceModel | None,
    status_lines: list[tuple[str, tuple[int, int, int]]],
    tracks: list | None = None,
    roi_polygon=None,
    roi_in_progress: bool = False,
    view: str = "height",
    colormap: str = "jet",
    t_min: float = 8.0,
    t_max: float = 35.0,
    show_mask: bool = True,
) -> np.ndarray:
    """The operator's window: what the camera sees and what the pipeline made of it."""
    if view == "height" and detection is not None and detection.height_mm is not None:
        image = colorize_height(detection.height_mm, t_min, t_max)
    else:
        near = far = None
        if surface is not None and np.any(surface.valid):
            # Anchor the colour ramp to the surface so the image does not re-scale every
            # time a hand enters frame.
            surface_depths = surface.d_surf[surface.valid]
            near = float(np.percentile(surface_depths, 2)) - 300
            far = float(np.percentile(surface_depths, 98)) + 100
        image = colorize_depth(depth_mm, colormap, near, far)

    if show_mask and detection is not None and detection.hover_mask is not None:
        overlay_mask(image, detection.hover_mask, BLUE, 0.25)
    if show_mask and detection is not None and detection.touch_mask is not None:
        overlay_mask(image, detection.touch_mask, MAGENTA, 0.40)

    if surface is not None:
        # Dim everything the pipeline is ignoring, so an ROI that is wrong looks wrong.
        dim_outside(image, surface.roi_mask)

    draw_roi(image, roi_polygon, closed=not roi_in_progress)

    if detection is not None:
        draw_candidates(image, detection.candidates, dim=bool(tracks))
    if tracks:
        draw_tracks(image, tracks)

    draw_text_panel(image, status_lines)
    return image


def render_surface(
    points: list[tuple[float, float]],
    size: tuple[int, int] = (960, 540),
    provisional: bool = True,
    calibrated: bool = False,
    labels: list[str] | None = None,
    color_ids: list[int] | None = None,
) -> np.ndarray:
    """Normalized projector space: what the projector will show once it arrives.

    Rendered on the laptop for now. Points outside [0..1] are drawn clamped at the edge
    and flagged, because silently dropping them hides mapping errors.
    """
    width, height = size
    canvas = np.full((height, width, 3), 18, dtype=np.uint8)

    # Grid at 10% intervals: makes it obvious where in the surface a touch landed.
    for i in range(1, 10):
        x = int(width * i / 10)
        y = int(height * i / 10)
        shade = (52, 46, 42) if i != 5 else (78, 70, 64)
        cv2.line(canvas, (x, 0), (x, height), shade, 1)
        cv2.line(canvas, (0, y), (width, y), shade, 1)
    cv2.rectangle(canvas, (0, 0), (width - 1, height - 1), (90, 82, 76), 1)

    for i, (nx, ny) in enumerate(points):
        out_of_bounds = not (0.0 <= nx <= 1.0 and 0.0 <= ny <= 1.0)
        px = int(np.clip(nx, 0.0, 1.0) * (width - 1))
        py = int(np.clip(ny, 0.0, 1.0) * (height - 1))

        # Key colour to the track ID where we have one, so a contact keeps its colour
        # here and in the controller view.
        key = color_ids[i] if color_ids and i < len(color_ids) else i
        color = RED if out_of_bounds else touch_color(key)

        cv2.circle(canvas, (px, py), 26, color, 2, cv2.LINE_AA)
        cv2.circle(canvas, (px, py), 6, color, -1, cv2.LINE_AA)

        label = labels[i] if labels and i < len(labels) else f"{nx:.3f}, {ny:.3f}"
        cv2.putText(canvas, label, (px + 32, py + 5), FONT, 0.44, color, 1, cv2.LINE_AA)

    if not calibrated:
        cv2.putText(
            canvas, "NO MAPPING - draw an ROI with [r]", (14, height - 16),
            FONT, 0.5, DIM, 1, cv2.LINE_AA,
        )
    elif provisional:
        # Say so loudly. This mapping is a stand-in and must not be mistaken for the
        # real homography, or its error will get blamed on the tracker later.
        cv2.putText(
            canvas, "PROVISIONAL MAPPING (ROI quad) - not a calibrated homography",
            (14, height - 16), FONT, 0.5, YELLOW, 1, cv2.LINE_AA,
        )

    return canvas
