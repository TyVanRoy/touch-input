"""Surface model tests.

The plane fit is the foundation: a millimetre of error here is a millimetre of error in
every touch height downstream, and the touch band is only 27mm wide.
"""

from __future__ import annotations

import numpy as np
import pytest

from touchwall.calibration.plane import (
    build_surface_model,
    deproject,
    fit_plane_ransac,
    load_surface,
    median_depth,
    plane_to_depth_map,
    roi_mask_from_polygon,
)
from touchwall.config import SurfaceConfig
from touchwall.types import Intrinsics


def test_plane_to_depth_map_is_geometrically_consistent(intrinsics, plane):
    """Every pixel's expected depth, deprojected, must land back on the plane."""
    normal, offset = plane
    d_surf, valid = plane_to_depth_map(normal, offset, intrinsics)

    points = deproject(d_surf, intrinsics)
    residuals = points[valid.ravel()] @ normal + offset

    assert np.abs(residuals).max() < 1e-2  # micrometres, i.e. pure float error


def test_plane_to_depth_map_varies_across_an_oblique_view(intrinsics, plane):
    """Sanity check that the fixture really is oblique.

    If this ever collapses to a constant, the other tests stop testing what they claim to.
    """
    normal, offset = plane
    d_surf, valid = plane_to_depth_map(normal, offset, intrinsics)
    spread = d_surf[valid].max() - d_surf[valid].min()
    assert spread > 1000  # more than a metre of depth across the image


def test_ransac_recovers_a_known_plane(intrinsics, plane, clean_wall, rng):
    normal, offset = plane
    noisy = clean_wall + rng.normal(0, 2.0, clean_wall.shape).astype(np.float32)
    points = deproject(noisy, intrinsics)

    found_normal, found_offset, inliers = fit_plane_ransac(points, 8.0, 200, rng)

    # Sign is arbitrary -- a plane has two equally valid normals.
    assert abs(float(found_normal @ normal)) > 0.9999
    assert abs(abs(found_offset) - offset) < 5.0
    assert inliers.mean() > 0.95


def test_ransac_rejects_intruding_objects(intrinsics, clean_wall, plane, rng):
    """A person or a ladder in frame during calibration must not tilt the plane."""
    normal, offset = plane
    contaminated = clean_wall.copy()
    contaminated[100:300, 100:400] -= 500.0  # a large object well in front of the wall

    points = deproject(contaminated, intrinsics)
    found_normal, _, inliers = fit_plane_ransac(points, 8.0, 300, rng)

    assert abs(float(found_normal @ normal)) > 0.999
    # The intruder is ~15% of the image and must land outside the inlier set.
    assert 0.80 < inliers.mean() < 0.90


def test_ransac_needs_three_points():
    with pytest.raises(ValueError):
        fit_plane_ransac(np.zeros((2, 3), dtype=np.float32))


def test_median_depth_ignores_holes():
    """Zero means 'no measurement', not 'a surface at zero millimetres'."""
    frames = [np.full((4, 4), 1000.0, np.float32) for _ in range(5)]
    frames[0][0, 0] = 0.0
    frames[1][0, 0] = 0.0
    frames[2][0, 0] = 0.0  # a majority of frames have no reading at this pixel

    result = median_depth(frames)

    assert result[0, 0] == pytest.approx(1000.0)  # not dragged toward zero
    assert result[1, 1] == pytest.approx(1000.0)


def test_median_depth_pixel_never_measured_stays_zero():
    frames = [np.full((4, 4), 1000.0, np.float32) for _ in range(3)]
    for frame in frames:
        frame[2, 2] = 0.0

    assert median_depth(frames)[2, 2] == 0.0


def test_build_surface_model_reports_health(clean_wall, intrinsics, rng):
    model = build_surface_model(clean_wall, intrinsics, SurfaceConfig(), rng=rng)

    ok, summary = model.is_healthy(min_coverage=0.70)
    assert ok, summary
    assert model.rms_mm < 8.0
    assert model.coverage > 0.95
    assert model.model == "plane"


def test_surface_model_reconstructs_expected_depth(clean_wall, intrinsics, rng):
    """The whole point of the model: d_surf must match the true surface per pixel."""
    model = build_surface_model(clean_wall, intrinsics, SurfaceConfig(), rng=rng)

    error = np.abs(model.d_surf[model.valid] - clean_wall[model.valid])
    assert error.mean() < 1.0
    assert error.max() < 5.0


def test_poor_coverage_is_reported_as_unhealthy(clean_wall, intrinsics, rng):
    """A surface that is mostly not a plane must fail the health check, not pass quietly."""
    lumpy = clean_wall.copy()
    yy, xx = np.mgrid[0:480, 0:848]
    lumpy += (np.sin(xx / 12.0) * np.cos(yy / 12.0) * 60).astype(np.float32)

    model = build_surface_model(lumpy, intrinsics, SurfaceConfig(), rng=rng)

    ok, summary = model.is_healthy(min_coverage=0.70)
    assert not ok
    assert "%" in summary or "RMS" in summary


def test_snapshot_model_keeps_the_measured_surface(clean_wall, intrinsics, rng):
    """Model (b): no planarity assumption, so a curved surface survives intact."""
    curved = clean_wall.copy()
    yy, xx = np.mgrid[0:480, 0:848]
    curved += (np.sin(xx / 200.0) * 120).astype(np.float32)

    config = SurfaceConfig()
    config.model = "snapshot"
    model = build_surface_model(curved, intrinsics, config, rng=rng)

    assert model.model == "snapshot"
    np.testing.assert_allclose(model.d_surf, curved)


def test_roi_mask_from_polygon():
    mask = roi_mask_from_polygon([[10, 10], [90, 10], [90, 90], [10, 90]], (100, 100))

    assert mask[50, 50]
    assert not mask[5, 5]
    assert mask.dtype == bool


def test_roi_restricts_the_fit(clean_wall, intrinsics, rng):
    """Rubbish outside the ROI must not influence the plane at all."""
    frame = clean_wall.copy()
    frame[:, 600:] = 300.0  # a wall of nonsense on the right-hand side

    roi = roi_mask_from_polygon([[20, 20], [560, 20], [560, 450], [20, 450]], frame.shape)
    model = build_surface_model(frame, intrinsics, SurfaceConfig(), roi, rng=rng)

    assert model.coverage > 0.95
    assert model.rms_mm < 2.0
    assert not model.valid[:, 700].any()  # outside the ROI is switched off entirely


def test_border_ring_follows_the_roi(clean_wall, intrinsics, rng):
    roi = roi_mask_from_polygon([[100, 100], [700, 100], [700, 400], [100, 400]], clean_wall.shape)
    model = build_surface_model(clean_wall, intrinsics, SurfaceConfig(), roi, rng=rng)

    ring = model.border_ring
    assert ring[100, 400]        # on the ROI edge
    assert not ring[250, 400]    # well inside
    assert not ring[50, 400]     # outside the ROI entirely


def test_border_ring_defaults_to_the_image_edge(surface):
    ring = surface.border_ring
    assert ring[0, 100]
    assert not ring[240, 424]


def test_save_and_load_round_trip(surface, tmp_path):
    path = surface.save(tmp_path / "surface.npz")
    loaded = load_surface(path)

    assert loaded is not None
    np.testing.assert_allclose(loaded.d_surf, surface.d_surf)
    np.testing.assert_allclose(loaded.normal, surface.normal)
    assert loaded.offset == pytest.approx(surface.offset)
    assert loaded.model == surface.model
    assert loaded.rms_mm == pytest.approx(surface.rms_mm)


def test_save_and_load_round_trip_with_roi(clean_wall, intrinsics, rng, tmp_path):
    roi = roi_mask_from_polygon([[50, 50], [700, 50], [700, 400], [50, 400]], clean_wall.shape)
    model = build_surface_model(clean_wall, intrinsics, SurfaceConfig(), roi, rng=rng)

    loaded = load_surface(model.save(tmp_path / "s.npz"))

    assert loaded is not None and loaded.roi_mask is not None
    np.testing.assert_array_equal(loaded.roi_mask, roi)


def test_load_rejects_a_model_from_a_different_resolution(surface, tmp_path):
    """A model built at another resolution is the wrong shape, not merely stale."""
    path = surface.save(tmp_path / "surface.npz")

    other = Intrinsics(640, 480, 380.0, 380.0, 320.0, 240.0)
    assert load_surface(path, other) is None


def test_load_missing_file_returns_none(tmp_path):
    assert load_surface(tmp_path / "nope.npz") is None
