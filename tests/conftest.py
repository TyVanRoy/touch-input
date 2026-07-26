"""Shared synthetic scene builders.

Everything here models the real geometry: a plane at ~2m viewed obliquely, because a
head-on plane hides exactly the bugs that oblique viewing exposes (blob smear along the
view axis, ray-plane intersections that vary strongly across the image).
"""

from __future__ import annotations

import numpy as np
import pytest

from touchwall.calibration.plane import build_surface_model, plane_to_depth_map
from touchwall.config import SurfaceConfig, TouchConfig
from touchwall.types import Intrinsics

WIDTH, HEIGHT = 848, 480
WALL_DISTANCE_MM = 2000.0


@pytest.fixture
def intrinsics() -> Intrinsics:
    return Intrinsics(WIDTH, HEIGHT, 420.0, 420.0, WIDTH / 2, HEIGHT / 2)


@pytest.fixture
def plane() -> tuple[np.ndarray, float]:
    """An obliquely-viewed wall: normal tilted well away from the optical axis."""
    normal = np.array([0.35, -0.15, -0.92])
    normal /= np.linalg.norm(normal)
    return normal, WALL_DISTANCE_MM


@pytest.fixture
def clean_wall(intrinsics, plane) -> np.ndarray:
    """Noise-free expected depth of the wall at every pixel."""
    normal, offset = plane
    d_surf, _ = plane_to_depth_map(normal, offset, intrinsics)
    return d_surf


@pytest.fixture
def rng() -> np.random.Generator:
    return np.random.default_rng(1234)


@pytest.fixture
def noisy_wall(clean_wall, rng) -> np.ndarray:
    """The wall as the sensor would actually report it, ~2mm of stereo noise."""
    return clean_wall + rng.normal(0, 2.0, clean_wall.shape).astype(np.float32)


@pytest.fixture
def surface(clean_wall, intrinsics, rng):
    """A surface model fitted to the clean wall."""
    return build_surface_model(clean_wall, intrinsics, SurfaceConfig(), rng=rng)


@pytest.fixture
def touch_config() -> TouchConfig:
    """Scalar thresholds, pinned explicitly.

    The detection tests assert against exact millimetre boundaries (a 9mm press is in the
    band, 7mm is not), which only means anything with a fixed threshold. Range-aware mode
    derives the floor from the surface distance and is covered in test_range_aware.py.
    """
    config = TouchConfig()
    config.threshold_mode = "scalar"
    return config


def press(
    depth: np.ndarray,
    center: tuple[int, int],
    height_mm: float = 15.0,
    radius: int = 9,
) -> np.ndarray:
    """Put a disc `height_mm` in front of the surface, i.e. closer to the camera.

    Returns a new array; callers usually want to press several times in a row.
    """
    out = depth.copy()
    yy, xx = np.mgrid[0 : depth.shape[0], 0 : depth.shape[1]]
    disc = (xx - center[0]) ** 2 + (yy - center[1]) ** 2 <= radius**2
    out[disc] -= height_mm
    return out


MEMBRANE_DISTANCE_MM = 1500.0


@pytest.fixture
def membrane_intrinsics() -> Intrinsics:
    return Intrinsics(WIDTH, HEIGHT, 420.0, 420.0, WIDTH / 2, HEIGHT / 2, baseline_m=0.095)


@pytest.fixture
def flat_membrane(membrane_intrinsics) -> np.ndarray:
    """A relaxed membrane viewed face-on -- the geometry that makes this rig attractive."""
    return np.full((HEIGHT, WIDTH), MEMBRANE_DISTANCE_MM, dtype=np.float32)


def bass_mode(
    shape: tuple[int, int],
    amplitude_mm: float = 20.0,
    wavelengths: tuple[float, float] = (1.6, 1.1),
    phase: float = 0.0,
) -> np.ndarray:
    """A low-spatial-frequency standing wave: the subwoofers moving the whole membrane.

    Quoted in wavelengths *across the frame*, not in Hz. The temporal frequency of a bass
    note is irrelevant here -- at 30fps we cannot sample 40-80Hz anyway, and would only
    see it aliased. What matters is that the mode is spatially broad compared to a finger,
    which is exactly what makes it separable.
    """
    height, width = shape
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    return (
        amplitude_mm
        * np.sin(2 * np.pi * wavelengths[0] * xx / width + phase)
        * np.cos(2 * np.pi * wavelengths[1] * yy / height + phase * 0.7)
    ).astype(np.float32)


def dent(
    depth: np.ndarray,
    center: tuple[int, int],
    depth_mm: float = 12.0,
    sigma_px: float = 7.0,
) -> np.ndarray:
    """A finger pressing into the membrane: a smooth gaussian bump toward the camera.

    Smooth, not hard-edged, which is why the membrane rig needs a peak-fitting detector
    rather than the rigid rig's blob centroid.
    """
    out = depth.copy()
    yy, xx = np.mgrid[0 : depth.shape[0], 0 : depth.shape[1]].astype(np.float32)
    bump = depth_mm * np.exp(
        -(((xx - center[0]) ** 2 + (yy - center[1]) ** 2) / (2 * sigma_px**2))
    )
    return out - bump


def press_wedge(
    depth: np.ndarray,
    center: tuple[int, int],
    tip_height_mm: float = 10.0,
    back_height_mm: float = 60.0,
    length: int = 40,
    radius: int = 8,
) -> np.ndarray:
    """A finger-shaped blob: tip near the surface, body rising away from it.

    This is what an obliquely-viewed finger actually looks like, and it is the case the
    closest-quartile centroid exists to handle -- the plain centroid of this shape sits
    well up the finger, not on the contact point.
    """
    out = depth.copy()
    cx, cy = center
    for i in range(length):
        fraction = i / max(length - 1, 1)
        height = tip_height_mm + (back_height_mm - tip_height_mm) * fraction
        y = cy + i
        if 0 <= y < out.shape[0]:
            x0, x1 = max(cx - radius, 0), min(cx + radius + 1, out.shape[1])
            out[y, x0:x1] -= height
    return out
