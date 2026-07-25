"""Camera pixels -> normalized projector space.

A single 3x3 homography, which is exact for our situation by construction: a plane
(the wall) viewed by a camera, mapped to a plane (the projected image). No lens model
needed -- least-squares over enough correspondence points absorbs the residue.

Two ways to obtain it:

  calibrated   Touch K projected crosshairs; least-squares fit. Accurate. Needs a
               projector, so it lands with calibration/homography.py next milestone.

  provisional  Take the four ROI corners the operator already clicked and map them to
               the unit square. Requires no projector and is available the moment an ROI
               exists, which is what makes the surface view useful before the projector
               arrives. It is *not* a calibration: the ROI corners are clicked by eye in
               the depth image, so the error is whatever the operator's aim was.

Invariant worth remembering: the homography depends on both camera pose and projector
pose. Move either and it must be redone. The plane fit depends only on the camera.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .config import CALIB_DIR

log = logging.getLogger(__name__)

DEFAULT_HOMOGRAPHY_PATH = CALIB_DIR / "homography.npz"


@dataclass
class Mapping:
    """Homography from depth-image pixels to normalized [0..1] surface coordinates."""

    matrix: np.ndarray          # (3, 3)
    provisional: bool = True
    reprojection_error: float = 0.0  # in normalized units; ~0.01 is 1cm on a 1m wall
    created_at: str = ""

    def to_surface(self, points: np.ndarray | list) -> np.ndarray:
        """Map camera pixels to normalized surface coordinates.

        Returns an (N, 2) array. Coordinates outside [0..1] are returned as-is rather
        than clamped -- callers need to be able to tell the difference between "at the
        edge" and "off the surface".
        """
        pts = np.asarray(points, dtype=np.float64).reshape(-1, 1, 2)
        if len(pts) == 0:
            return np.empty((0, 2), dtype=np.float64)
        return cv2.perspectiveTransform(pts, self.matrix).reshape(-1, 2)

    def save(self, path: Path | str = DEFAULT_HOMOGRAPHY_PATH) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            matrix=self.matrix,
            provisional=self.provisional,
            reprojection_error=self.reprojection_error,
            created_at=self.created_at,
        )
        return path


def load_mapping(path: Path | str = DEFAULT_HOMOGRAPHY_PATH) -> Mapping | None:
    path = Path(path)
    if not path.exists():
        return None
    data = np.load(path, allow_pickle=False)
    return Mapping(
        matrix=data["matrix"],
        provisional=bool(data["provisional"]),
        reprojection_error=float(data["reprojection_error"]),
        created_at=str(data["created_at"]),
    )


def map_touches(touches: list, mapping: "Mapping | None") -> list:
    """Fill in `surf_xy` on tracked touches, in place.

    The tracker deliberately knows nothing about projector space -- it works in camera
    pixels -- so this is the seam where the two meet. With no mapping yet, `surf_xy`
    stays at its default rather than being faked from image coordinates: a wrong mapping
    silently producing plausible numbers is worse than an obviously absent one.
    """
    if mapping is None or not touches:
        return touches

    mapped = mapping.to_surface([t.cam_xy for t in touches])
    for touch, (x, y) in zip(touches, mapped):
        touch.surf_xy = (float(x), float(y))
    return touches


def order_quad(points: np.ndarray | list) -> np.ndarray:
    """Sort four points into top-left, top-right, bottom-right, bottom-left.

    The operator clicks ROI corners in whatever order they please; the mapping needs a
    consistent winding or the surface view comes out mirrored or rotated.
    """
    pts = np.asarray(points, dtype=np.float32).reshape(-1, 2)
    if len(pts) != 4:
        raise ValueError(f"need exactly 4 points, got {len(pts)}")

    centroid = pts.mean(axis=0)
    angles = np.arctan2(pts[:, 1] - centroid[1], pts[:, 0] - centroid[0])
    ordered = pts[np.argsort(angles)]  # counter-clockwise in image coords (y down)

    # Rotate so the corner nearest the image origin comes first.
    start = int(np.argmin(ordered.sum(axis=1)))
    return np.roll(ordered, -start, axis=0)


def provisional_from_roi(polygon: np.ndarray | list) -> Mapping | None:
    """Build a stand-in mapping from the four ROI corners.

    Only defined for a 4-corner ROI: a polygon with more corners describes a region, not
    a rectangle, and there is no sensible unit square to map it to.
    """
    pts = np.asarray(polygon, dtype=np.float32).reshape(-1, 2)
    if len(pts) != 4:
        return None

    source = order_quad(pts)
    destination = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=np.float32)
    matrix = cv2.getPerspectiveTransform(source, destination)

    return Mapping(matrix=matrix.astype(np.float64), provisional=True)
