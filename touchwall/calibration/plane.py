"""Surface model: what the depth image looks like with nothing in front of it.

The whole touch pipeline reduces to "how far is this pixel in front of where the surface
should be", so everything depends on a good per-pixel map of expected surface depth,
`D_surf`. Build it once at calibration time and runtime detection becomes pure array
arithmetic.

Two ways to build it:

  plane     RANSAC-fit a plane to the depth cloud, then compute the expected depth of
            every pixel by ray-plane intersection. Robust: people and clutter in frame
            during calibration get rejected as outliers, and holes in the depth image get
            filled with a sensible extrapolation rather than a guess.

  snapshot  Use the median depth map directly. No planarity assumption, so it handles
            curved and irregular surfaces, but it inherits every hole and is far more
            sensitive to the camera shifting afterwards.
"""

from __future__ import annotations

import logging
import time
import warnings
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import cv2
import numpy as np

from ..config import CALIB_DIR, SurfaceConfig
from ..types import Intrinsics

log = logging.getLogger(__name__)

DEFAULT_SURFACE_PATH = CALIB_DIR / "surface.npz"


@dataclass
class SurfaceModel:
    """Per-pixel expected surface depth, plus the metadata to judge whether to trust it."""

    d_surf: np.ndarray        # (H, W) float32, expected surface depth in mm; 0 = unusable
    valid: np.ndarray         # (H, W) bool, where d_surf means something
    intrinsics: Intrinsics
    model: str                # "plane" | "snapshot"
    rms_mm: float             # spread of inliers about the fitted plane
    coverage: float           # fraction of ROI pixels that fit the plane
    normal: np.ndarray | None = None   # (3,) unit normal, plane model only
    offset: float | None = None        # plane constant d in n.X + d = 0, mm
    roi_mask: np.ndarray | None = None  # (H, W) bool; None = whole frame
    created_at: str = ""

    @property
    def shape(self) -> tuple[int, int]:
        return self.d_surf.shape  # type: ignore[return-value]

    def height_field(self, depth_mm: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Millimetres in front of the surface, per pixel, and where that is meaningful.

        For a rigid surface this is simply the plane subtraction -- which is the whole
        payoff of precomputing `d_surf` at calibration time. A membrane surface would do
        considerably more work here, and detection would neither know nor care.
        """
        valid = (depth_mm > 0) & self.valid
        if self.roi_mask is not None:
            valid = valid & self.roi_mask

        # Subtract unconditionally, then zero the invalid pixels by multiplying through
        # the mask. Both are meaningfully faster than a `where=`-masked subtract or
        # boolean fancy-indexing, and this runs on every frame.
        height = self.d_surf - depth_mm
        height *= valid

        return height, valid

    @cached_property
    def border_ring(self) -> np.ndarray:
        """One-pixel rim of the usable region, as a boolean mask.

        Detection rejects blobs that touch this rim -- an arm entering frame from outside
        rather than a fingertip surrounded by surface. Cached because it depends only on
        the ROI, which changes at recalibration, not per frame.
        """
        roi = (
            np.ones(self.shape, dtype=np.uint8)
            if self.roi_mask is None
            else self.roi_mask.astype(np.uint8)
        )
        # borderValue=0 makes the image edge behave like the edge of the ROI, so a blob
        # running off the side of the frame is caught by the same test.
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        eroded = cv2.erode(roi, kernel, iterations=1, borderValue=0)
        return roi.astype(bool) & ~eroded.astype(bool)

    def is_healthy(self, min_coverage: float, max_rms_mm: float = 8.0) -> tuple[bool, str]:
        """Judge the fit the way the operator would want it judged, in one line."""
        if self.model == "snapshot":
            return True, f"snapshot model, {self.coverage:.0%} of ROI has depth"
        if self.coverage < min_coverage:
            return False, (
                f"only {self.coverage:.0%} of the ROI fits a plane "
                f"(want >{min_coverage:.0%}) -- crooked aim, clutter, or a non-flat surface"
            )
        if self.rms_mm > max_rms_mm:
            return False, (
                f"plane RMS {self.rms_mm:.1f}mm is above {max_rms_mm:.0f}mm -- "
                f"noisy depth or a textured/reflective surface"
            )
        return True, f"plane RMS {self.rms_mm:.1f}mm, {self.coverage:.0%} coverage"

    # -- persistence ----------------------------------------------------------------

    def save(self, path: Path | str = DEFAULT_SURFACE_PATH) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            d_surf=self.d_surf,
            valid=self.valid,
            model=self.model,
            rms_mm=self.rms_mm,
            coverage=self.coverage,
            normal=self.normal if self.normal is not None else np.zeros(3),
            has_normal=self.normal is not None,
            offset=self.offset if self.offset is not None else 0.0,
            roi_mask=self.roi_mask if self.roi_mask is not None else np.zeros(0, dtype=bool),
            has_roi=self.roi_mask is not None,
            created_at=self.created_at,
            **{f"intr_{k}": v for k, v in self.intrinsics.to_dict().items()},
        )
        log.info("saved surface model to %s", path)
        return path


def load_surface(
    path: Path | str = DEFAULT_SURFACE_PATH,
    intrinsics: Intrinsics | None = None,
) -> SurfaceModel | None:
    """Load a saved model, or None if there isn't a usable one.

    If current intrinsics are supplied they are checked against the saved ones: a model
    built at a different resolution is not merely inaccurate, it is the wrong shape, and
    failing loudly here beats a confusing broadcast error mid-frame.
    """
    path = Path(path)
    if not path.exists():
        return None

    data = np.load(path, allow_pickle=False)
    saved_intr = Intrinsics(
        width=int(data["intr_width"]),
        height=int(data["intr_height"]),
        fx=float(data["intr_fx"]),
        fy=float(data["intr_fy"]),
        ppx=float(data["intr_ppx"]),
        ppy=float(data["intr_ppy"]),
    )

    if intrinsics is not None and (
        (saved_intr.width, saved_intr.height) != (intrinsics.width, intrinsics.height)
    ):
        log.warning(
            "saved surface model is %dx%d but the camera is %dx%d -- ignoring it, recalibrate with [p]",
            saved_intr.width,
            saved_intr.height,
            intrinsics.width,
            intrinsics.height,
        )
        return None

    model = SurfaceModel(
        d_surf=data["d_surf"],
        valid=data["valid"],
        intrinsics=saved_intr,
        model=str(data["model"]),
        rms_mm=float(data["rms_mm"]),
        coverage=float(data["coverage"]),
        normal=data["normal"] if bool(data["has_normal"]) else None,
        offset=float(data["offset"]) if bool(data["has_normal"]) else None,
        roi_mask=data["roi_mask"] if bool(data["has_roi"]) else None,
        created_at=str(data["created_at"]),
    )
    log.info("loaded surface model from %s (%s)", path, model.created_at)
    return model


# -- calibration --------------------------------------------------------------------


def median_depth(frames: list[np.ndarray]) -> np.ndarray:
    """Per-pixel median over a burst of frames, ignoring holes.

    A plain median would let zeros (no measurement) drag the result toward the camera.
    Masking them means a pixel that was valid in even one frame gets a real value, and
    only a pixel that was never valid stays zero.
    """
    stack = np.stack(frames).astype(np.float32)
    masked = np.where(stack > 0, stack, np.nan)

    # A pixel that was never measured in any frame is an all-NaN slice. That is a normal
    # outcome, not a problem -- it becomes 0 below and is excluded from the fit -- so
    # silence the warning rather than printing one per calibration.
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="All-NaN slice encountered")
        median = np.nanmedian(masked, axis=0)

    return np.nan_to_num(median, nan=0.0).astype(np.float32)


def deproject(
    depth_mm: np.ndarray,
    intrinsics: Intrinsics,
    pixels: np.ndarray | None = None,
) -> np.ndarray:
    """Pixels + depth -> 3D points in camera space (mm).

    Plain pinhole, which is exact here: the D400 depth stream is already rectified, so its
    distortion model is `none` and this matches rs2_deproject_pixel_to_point identically.
    Vectorized because we do this for thousands of points at calibration time.
    """
    if pixels is None:
        height, width = depth_mm.shape
        vs, us = np.mgrid[0:height, 0:width]
        us = us.ravel()
        vs = vs.ravel()
        zs = depth_mm.ravel()
    else:
        us = pixels[:, 0].astype(np.float32)
        vs = pixels[:, 1].astype(np.float32)
        zs = depth_mm[pixels[:, 1].astype(int), pixels[:, 0].astype(int)]

    xs = (us - intrinsics.ppx) / intrinsics.fx * zs
    ys = (vs - intrinsics.ppy) / intrinsics.fy * zs
    return np.stack([xs, ys, zs], axis=-1).astype(np.float32)


def fit_plane_ransac(
    points: np.ndarray,
    threshold_mm: float = 8.0,
    iterations: int = 200,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, float, np.ndarray]:
    """RANSAC plane fit. Returns (unit normal, offset, inlier mask) for n.X + d = 0.

    RANSAC rather than a least-squares fit because the operator's own body, a ladder, or
    a bag on the floor will be in frame during calibration, and a least-squares fit would
    quietly tilt the plane toward them.

    All candidate hypotheses are scored in one vectorized pass -- 200 iterations against
    5000 points is a single million-element array, cheaper than looping in Python.
    """
    rng = rng or np.random.default_rng()
    n_points = len(points)
    if n_points < 3:
        raise ValueError(f"need at least 3 points to fit a plane, got {n_points}")

    # Candidate planes: one per random triplet.
    idx = rng.integers(0, n_points, size=(iterations, 3))
    triplets = points[idx]                                   # (iters, 3, 3)
    normals = np.cross(
        triplets[:, 1] - triplets[:, 0],
        triplets[:, 2] - triplets[:, 0],
    )                                                        # (iters, 3)

    norms = np.linalg.norm(normals, axis=1, keepdims=True)
    # Degenerate triplets (collinear or coincident) produce a zero normal; neutralise them
    # so they score zero inliers instead of dividing by zero.
    good = norms[:, 0] > 1e-6
    norms[~good] = 1.0
    normals = normals / norms

    offsets = -np.einsum("ij,ij->i", normals, triplets[:, 0])  # (iters,)

    distances = np.abs(points @ normals.T + offsets)          # (n_points, iters)
    inlier_counts = (distances < threshold_mm).sum(axis=0)
    inlier_counts[~good] = 0

    best = int(np.argmax(inlier_counts))
    if inlier_counts[best] < 3:
        raise RuntimeError("RANSAC found no plane -- is the camera looking at a surface?")

    normal, offset = normals[best], offsets[best]
    inliers = np.abs(points @ normal + offset) < threshold_mm

    # Refine on the full inlier set: the winning triplet fixes which points belong to the
    # plane, but three points is a noisy estimate of where it actually lies.
    normal, offset = _fit_plane_svd(points[inliers])
    inliers = np.abs(points @ normal + offset) < threshold_mm

    return normal, float(offset), inliers


def _fit_plane_svd(points: np.ndarray) -> tuple[np.ndarray, float]:
    """Least-squares plane through a point set: the normal is the smallest singular vector."""
    centroid = points.mean(axis=0)
    _, _, vh = np.linalg.svd(points - centroid, full_matrices=False)
    normal = vh[-1]
    normal = normal / np.linalg.norm(normal)
    return normal, float(-normal @ centroid)


def plane_to_depth_map(
    normal: np.ndarray,
    offset: float,
    intrinsics: Intrinsics,
) -> tuple[np.ndarray, np.ndarray]:
    """Expected surface depth at every pixel, by ray-plane intersection.

    Each pixel defines a ray from the origin through (x, y, 1) in normalized camera
    coordinates. Substituting into n.X + d = 0 gives t = -d / (n.dir), and since the ray's
    z-component is 1, t *is* the depth we expect to measure at that pixel.

    This is the step that makes runtime detection a subtraction rather than any geometry.
    """
    height, width = intrinsics.height, intrinsics.width
    vs, us = np.mgrid[0:height, 0:width].astype(np.float32)

    dir_x = (us - intrinsics.ppx) / intrinsics.fx
    dir_y = (vs - intrinsics.ppy) / intrinsics.fy

    denominator = normal[0] * dir_x + normal[1] * dir_y + normal[2]

    # Rays nearly parallel to the plane have no usable intersection: the surface is
    # edge-on there and a tiny numerical wobble swings the depth enormously.
    usable = np.abs(denominator) > 1e-6
    d_surf = np.zeros((height, width), dtype=np.float32)
    np.divide(-offset, denominator, out=d_surf, where=usable)

    # An intersection behind the camera is not a surface we can see.
    valid = usable & (d_surf > 0)
    d_surf[~valid] = 0.0

    return d_surf, valid


def calibrate_surface(
    camera,
    config: SurfaceConfig,
    roi_mask: np.ndarray | None = None,
    rng: np.random.Generator | None = None,
) -> SurfaceModel:
    """Capture a burst of frames with a clear surface and build the surface model."""
    intrinsics = camera.intrinsics
    n_frames = config.calib_frames

    log.info("capturing %d frames for surface calibration...", n_frames)
    frames: list[np.ndarray] = []
    for frame in camera.frames():
        frames.append(frame.depth_mm)
        if len(frames) >= n_frames:
            break

    median = median_depth(frames)
    return build_surface_model(median, intrinsics, config, roi_mask, rng)


def build_surface_model(
    median: np.ndarray,
    intrinsics: Intrinsics,
    config: SurfaceConfig,
    roi_mask: np.ndarray | None = None,
    rng: np.random.Generator | None = None,
) -> SurfaceModel:
    """Turn a clean median depth map into a SurfaceModel. Separated out so tests can
    drive it with synthetic data and no camera."""
    created_at = time.strftime("%Y-%m-%dT%H:%M:%S")

    has_depth = median > 0
    consider = has_depth & roi_mask if roi_mask is not None else has_depth

    if config.model == "snapshot":
        # Model (b): trust the measurement, assume nothing about shape.
        coverage = float(consider.sum()) / float(
            roi_mask.sum() if roi_mask is not None else median.size
        )
        return SurfaceModel(
            d_surf=median.copy(),
            valid=consider,
            intrinsics=intrinsics,
            model="snapshot",
            rms_mm=0.0,
            coverage=coverage,
            roi_mask=roi_mask,
            created_at=created_at,
        )

    candidate_pixels = np.argwhere(consider)  # (N, 2) as (row, col)
    if len(candidate_pixels) < 100:
        raise RuntimeError(
            f"only {len(candidate_pixels)} pixels have depth inside the ROI -- "
            "check the camera is aimed at the surface and the ROI is drawn correctly"
        )

    rng = rng or np.random.default_rng()
    sample_size = min(config.ransac.sample_size, len(candidate_pixels))
    chosen = rng.choice(len(candidate_pixels), size=sample_size, replace=False)
    sample = candidate_pixels[chosen]
    pixels_uv = np.stack([sample[:, 1], sample[:, 0]], axis=-1)  # (u, v)

    points = deproject(median, intrinsics, pixels_uv)

    normal, offset, inliers = fit_plane_ransac(
        points,
        threshold_mm=config.ransac.threshold_mm,
        iterations=config.ransac.iterations,
        rng=rng,
    )

    residuals = points[inliers] @ normal + offset
    rms = float(np.sqrt(np.mean(residuals**2)))
    coverage = float(inliers.sum()) / float(len(points))

    d_surf, valid = plane_to_depth_map(normal, offset, intrinsics)
    if roi_mask is not None:
        valid = valid & roi_mask

    log.info(
        "plane fit: RMS %.2fmm, coverage %.1f%% (%d/%d sampled points)",
        rms,
        coverage * 100,
        int(inliers.sum()),
        len(points),
    )

    return SurfaceModel(
        d_surf=d_surf,
        valid=valid,
        intrinsics=intrinsics,
        model="plane",
        rms_mm=rms,
        coverage=coverage,
        normal=normal,
        offset=offset,
        roi_mask=roi_mask,
        created_at=created_at,
    )


def roi_mask_from_polygon(
    polygon: list[list[int]] | np.ndarray,
    shape: tuple[int, int],
) -> np.ndarray:
    """Boolean mask of the operator-drawn region of interest.

    Everything outside is ignored entirely -- this is what masks off the floor, the
    ceiling, and the people standing beside the wall.
    """
    mask = np.zeros(shape, dtype=np.uint8)
    points = np.asarray(polygon, dtype=np.int32).reshape(-1, 1, 2)
    cv2.fillPoly(mask, [points], 1)
    return mask.astype(bool)
