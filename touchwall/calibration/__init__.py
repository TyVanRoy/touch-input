"""Calibration routines.

Two independent calibrations, and the order matters:

  plane      depends only on where the camera is pointing
  homography depends on the camera *and* the projector

So: aim the camera, fit the plane, then calibrate the homography. Moving either device
invalidates the homography; moving the camera invalidates both.
"""

from .base import Surface
from .plane import SurfaceModel, calibrate_surface, load_surface, roi_mask_from_polygon

__all__ = [
    "Surface",
    "SurfaceModel",
    "calibrate_surface",
    "load_surface",
    "roi_mask_from_polygon",
]
