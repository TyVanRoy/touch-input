"""The membrane rig: stretched fabric, camera behind it, touch as deformation.

A second sensing modality (addendum section 4). Fabric under tension on a frame, depth
camera **behind** the screen viewing it face-on, rear projection. A finger never crosses
the surface -- it dents it toward the camera.

Why it is worth supporting:

  - Face-on geometry, so no grazing smear and a uniform pixel footprint everywhere.
  - Occlusion is structurally impossible: every body is behind an opaque membrane.
  - No hover ambiguity. No press means no dent means no touch.
  - Dent depth *is* pressure -- an expressive axis the rigid wall cannot offer.

And the problem it creates: **at a rave the subwoofers make the whole membrane breathe.**
A fixed reference surface would then report a whole-screen touch on every kick drum.

The fix, and the central idea here: bass breathing and finger dents are separable by
**spatial frequency, not by time.** Membrane resonance modes are low spatial frequency --
whole-screen or half-screen bulges. A fingertip dent is high spatial frequency, a few
centimetres across. So subtract a heavily blurred copy of the height field from itself and
the breathing goes, every frame, with zero temporal lag.

Zero lag matters. A temporal background model would lag a bass transient by its whole
window length, *and* would slowly absorb a stationary held touch until the contact
vanished under the finger.

Everything here is validated against synthetic dents only; no fabric has been stretched
yet. See tools/make_synthetic_recording.py --membrane.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import cv2
import numpy as np

from .config import CALIB_DIR, MembraneConfig
from .detection import DetectionResult
from .types import Intrinsics, TouchCandidate

log = logging.getLogger(__name__)

DEFAULT_MEMBRANE_PATH = CALIB_DIR / "membrane.npz"

# The baseline blur is enormous -- hundreds of pixels -- and a naive GaussianBlur at that
# radius is far too slow for a frame loop. Blurring a downsampled copy is visually
# identical for a low-pass and about two orders of magnitude cheaper.
_LOWPASS_DOWNSCALE = 8


@dataclass
class MembraneSurface:
    """A tensioned fabric viewed face-on from behind. Implements the Surface protocol.

    `rest_depth` is the relaxed membrane, captured the same way a snapshot surface is.
    Unlike a rigid surface it is *not* the reference used per frame -- the reference is
    recomputed every frame as a spatial low-pass of the current height field, which is
    what makes the rig immune to the membrane moving as a whole.
    """

    rest_depth: np.ndarray
    valid: np.ndarray
    intrinsics: Intrinsics
    config: MembraneConfig
    roi_mask: np.ndarray | None = None
    coverage: float = 1.0
    created_at: str = ""

    # -- Surface protocol -----------------------------------------------------------

    @property
    def shape(self) -> tuple[int, int]:
        return self.rest_depth.shape  # type: ignore[return-value]

    @cached_property
    def baseline_sigma_px(self) -> float:
        """Blur width in pixels, from a width in millimetres on the actual surface.

        Must be wide relative to a finger and narrow relative to a membrane mode. Quoted
        in millimetres in config because that is the physical constraint; converted here
        because the camera's distance decides what that means in pixels.
        """
        depths = self.rest_depth[self.valid]
        mean_depth_mm = float(np.mean(depths)) if depths.size else 1500.0
        px_per_mm = self.intrinsics.fx / max(mean_depth_mm, 1.0)
        return max(self.config.baseline_sigma_mm * px_per_mm, 2.0)

    @cached_property
    def trusted(self) -> np.ndarray:
        """Where the high-passed signal can be believed.

        A Gaussian blur cannot see past the frame edge, so within roughly a blur radius of
        the boundary the baseline is estimated from reflected data and is wrong. Measured:
        with a 20mm bass mode the interior residual is ~2mm but the edge residual is ~6mm,
        which is enough to trip any sensible dent threshold. Rather than raise the
        threshold globally and lose sensitivity everywhere, distrust the margin.

        On a real rig this costs nothing: that margin is where the fabric meets the frame.
        """
        margin = int(round(self.baseline_sigma_px * self.config.edge_margin_sigmas))
        trusted = np.zeros(self.shape, dtype=bool)
        if margin * 2 >= min(self.shape):
            trusted[:] = True  # tiny frame or huge blur; better to trust than to blank
            return trusted

        trusted[margin:-margin, margin:-margin] = True
        return trusted & self.valid

    @cached_property
    def border_ring(self) -> np.ndarray:
        roi = (
            np.ones(self.shape, dtype=np.uint8)
            if self.roi_mask is None
            else self.roi_mask.astype(np.uint8)
        )
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        eroded = cv2.erode(roi, kernel, iterations=1, borderValue=0)
        return roi.astype(bool) & ~eroded.astype(bool)

    def _lowpass(self, field: np.ndarray) -> np.ndarray:
        """Heavily blurred copy of the field: the membrane's current global shape."""
        height, width = field.shape
        small = cv2.resize(
            field,
            (max(width // _LOWPASS_DOWNSCALE, 8), max(height // _LOWPASS_DOWNSCALE, 8)),
            interpolation=cv2.INTER_AREA,
        )
        blurred = cv2.GaussianBlur(
            small, (0, 0), max(self.baseline_sigma_px / _LOWPASS_DOWNSCALE, 0.8)
        )
        return cv2.resize(blurred, (width, height), interpolation=cv2.INTER_LINEAR)

    def height_field(self, depth_mm: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Dent depth per pixel: the spatially high-passed deformation.

        Positive means dented toward the camera, i.e. pressed. The global shape of the
        membrane -- sag, tension drift, and whatever the subwoofers are doing -- is
        removed here rather than assumed away.
        """
        valid = (depth_mm > 0) & self.valid
        if self.roi_mask is not None:
            valid = valid & self.roi_mask

        deformation = self.rest_depth - depth_mm
        deformation *= valid

        return deformation - self._lowpass(deformation), valid & self.trusted

    def save(self, path: Path | str = DEFAULT_MEMBRANE_PATH) -> Path:
        """Persist the relaxed membrane, so a restart does not need recalibrating.

        Only the rest shape is stored. The per-frame baseline is recomputed spatially
        every frame by definition -- storing it would be storing one moment of a moving
        membrane, which is exactly the thing this rig refuses to rely on.
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            rest_depth=self.rest_depth,
            valid=self.valid,
            coverage=self.coverage,
            created_at=self.created_at,
            roi_mask=self.roi_mask if self.roi_mask is not None else np.zeros(0, dtype=bool),
            has_roi=self.roi_mask is not None,
            **{f"intr_{k}": (v if v is not None else -1.0)
               for k, v in self.intrinsics.to_dict().items()},
        )
        log.info("saved membrane surface to %s", path)
        return path

    def is_healthy(self, min_coverage: float, max_rms_mm: float = 8.0) -> tuple[bool, str]:
        if self.coverage < min_coverage:
            return False, (
                f"only {self.coverage:.0%} of the membrane returns depth "
                f"-- is the fabric IR-transparent, or the camera too close?"
            )
        return True, (
            f"membrane, {self.coverage:.0%} coverage, "
            f"baseline sigma {self.baseline_sigma_px:.0f}px"
        )


def load_membrane_surface(
    config: MembraneConfig,
    path: Path | str = DEFAULT_MEMBRANE_PATH,
    intrinsics: Intrinsics | None = None,
) -> MembraneSurface | None:
    """Load a saved membrane calibration, or None if there isn't a usable one."""
    path = Path(path)
    if not path.exists():
        return None

    data = np.load(path, allow_pickle=False)
    saved_baseline = float(data["intr_baseline_m"])
    saved = Intrinsics(
        width=int(data["intr_width"]),
        height=int(data["intr_height"]),
        fx=float(data["intr_fx"]),
        fy=float(data["intr_fy"]),
        ppx=float(data["intr_ppx"]),
        ppy=float(data["intr_ppy"]),
        baseline_m=saved_baseline if saved_baseline > 0 else None,
    )

    if intrinsics is not None and (saved.width, saved.height) != (
        intrinsics.width,
        intrinsics.height,
    ):
        log.warning(
            "saved membrane surface is %dx%d but the camera is %dx%d -- ignoring it",
            saved.width, saved.height, intrinsics.width, intrinsics.height,
        )
        return None

    return MembraneSurface(
        rest_depth=data["rest_depth"],
        valid=data["valid"],
        intrinsics=saved,
        config=config,
        roi_mask=data["roi_mask"] if bool(data["has_roi"]) else None,
        coverage=float(data["coverage"]),
        created_at=str(data["created_at"]),
    )


def build_membrane_surface(
    rest_depth: np.ndarray,
    intrinsics: Intrinsics,
    config: MembraneConfig,
    roi_mask: np.ndarray | None = None,
) -> MembraneSurface:
    has_depth = rest_depth > 0
    considered = has_depth & roi_mask if roi_mask is not None else has_depth
    total = float(roi_mask.sum()) if roi_mask is not None else float(rest_depth.size)

    surface = MembraneSurface(
        rest_depth=rest_depth.astype(np.float32),
        valid=considered,
        intrinsics=intrinsics,
        config=config,
        roi_mask=roi_mask,
        coverage=float(considered.sum()) / max(total, 1.0),
        created_at=time.strftime("%Y-%m-%dT%H:%M:%S"),
    )
    log.info("membrane surface: %s", surface.is_healthy(0.7)[1])
    return surface


# -- detection -----------------------------------------------------------------------


def _refine_peak(field: np.ndarray, x: int, y: int) -> tuple[float, float]:
    """Sub-pixel peak position by fitting a parabola through three samples per axis.

    A dent is a smooth analytic bump, not a hard-edged blob, so its centre can be located
    well below the pixel footprint -- which is why the rigid rig's closest-quartile
    centroid is the wrong estimator here. The fit averages over the shape rather than
    thresholding it.
    """
    height, width = field.shape
    offsets = []

    for axis in (0, 1):
        if axis == 0:
            lo = field[y, x - 1] if x > 0 else field[y, x]
            hi = field[y, x + 1] if x < width - 1 else field[y, x]
        else:
            lo = field[y - 1, x] if y > 0 else field[y, x]
            hi = field[y + 1, x] if y < height - 1 else field[y, x]

        centre = field[y, x]
        denominator = lo - 2.0 * centre + hi
        # A flat or upward-curving neighbourhood has no parabolic peak to find.
        offset = 0.5 * (lo - hi) / denominator if abs(denominator) > 1e-6 else 0.0
        offsets.append(float(np.clip(offset, -1.0, 1.0)))

    return x + offsets[0], y + offsets[1]


def detect_dents(
    depth_mm: np.ndarray,
    surface: MembraneSurface,
    config: MembraneConfig,
) -> DetectionResult:
    """Find fingertip dents in a membrane.

    Smooth, threshold, take local maxima, refine each to sub-pixel. Non-maximum
    suppression is done with a dilation compare, which handles two fingers close enough
    that their dents merge into one connected region.
    """
    signal, valid = surface.height_field(depth_mm)

    smoothed = cv2.GaussianBlur(signal, (0, 0), max(config.smooth_px, 0.5))
    above = (smoothed > config.t_dent_on_mm) & valid

    if not above.any():
        return DetectionResult(height_mm=signal, touch_mask=above.view(np.uint8))

    # A pixel is a local maximum when dilation over the suppression radius does not
    # raise it. Cheaper and more robust than sorting candidate peaks.
    #
    # A rectangular structuring element, not elliptical: OpenCV decomposes rectangular
    # morphology into separable passes, making it ~6x faster at this radius, and the only
    # difference is very slightly wider suppression at the diagonal corners -- irrelevant
    # when the radius is already a tuning parameter.
    radius = max(int(config.nms_radius_px), 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (radius * 2 + 1, radius * 2 + 1))
    peaks = np.argwhere((smoothed >= cv2.dilate(smoothed, kernel)) & above)

    # Area is the extent of the dent around its peak, which is what the area filter and
    # the debug overlay both want. Dents have no hard edge, so it is measured against the
    # release threshold rather than the detection one.
    extent = (smoothed > config.t_dent_off_mm).astype(np.uint8)
    ring = surface.border_ring

    candidates: list[TouchCandidate] = []
    rejected = 0

    for y, x in peaks:
        y, x = int(y), int(x)
        y0, y1 = max(y - radius, 0), min(y + radius + 1, smoothed.shape[0])
        x0, x1 = max(x - radius, 0), min(x + radius + 1, smoothed.shape[1])
        area = int(extent[y0:y1, x0:x1].sum())

        if area < config.min_area_px:
            rejected += 1
            continue
        if config.reject_border and ring[y0:y1, x0:x1].any():
            rejected += 1
            continue

        refined_x, refined_y = _refine_peak(smoothed, x, y)
        candidates.append(
            TouchCandidate(
                cam_xy=(refined_x, refined_y),
                depth_mm=float(smoothed[y, x]),
                area_px=area,
            )
        )

    return DetectionResult(
        candidates=candidates,
        height_mm=signal,
        touch_mask=above.view(np.uint8),
        rejected=rejected,
    )


def dent_pressure(dent_mm: float, config: MembraneConfig) -> float:
    """Dent depth as 0..1.

    Unlike the rigid rig's band position, this is a real physical pressure axis. Full
    scale is per-fabric -- tension varies with every install -- so it is calibrated by
    having the operator press hard a few times, never hardcoded.
    """
    return float(np.clip(dent_mm / max(config.dent_full_scale_mm, 1e-3), 0.0, 1.0))
