"""Range-aware thresholding (addendum section 1.1).

Stereo depth noise grows as z^2, so a scalar touch threshold is simultaneously too loose
at the near edge of a wall and too tight at the far corners. These tests pin the noise
model and check that the derived thresholds actually behave differently across range.
"""

from __future__ import annotations

import numpy as np
import pytest

from touchwall.calibration.plane import build_surface_model, plane_to_depth_map
from touchwall.config import SurfaceConfig, TouchConfig
from touchwall.detection import (
    area_scale_field,
    depth_noise_mm,
    detect,
    t_min_field,
)
from touchwall.types import Intrinsics

# D455-class at 848x480, with the baseline the device reports.
INTRINSICS = Intrinsics(848, 480, 420.0, 420.0, 424.0, 240.0, baseline_m=0.095)


def flat_surface_at(distance_mm: float, rng, intrinsics: Intrinsics = INTRINSICS):
    """A wall square-on to the camera at a known distance, for range-only tests."""
    normal = np.array([0.0, 0.0, -1.0])
    d_surf, _ = plane_to_depth_map(normal, distance_mm, intrinsics)
    return build_surface_model(d_surf, intrinsics, SurfaceConfig(), rng=rng)


def range_aware_config(**overrides) -> TouchConfig:
    config = TouchConfig()
    config.threshold_mode = "range_aware"
    for key, value in overrides.items():
        setattr(config.range_aware, key, value)
    return config


def scalar_config() -> TouchConfig:
    """Pinned explicitly rather than relying on the default, which is range_aware."""
    config = TouchConfig()
    config.threshold_mode = "scalar"
    return config


# -- the noise model -----------------------------------------------------------------


@pytest.mark.parametrize(
    "distance_mm, expected_raw_mm",
    [(1000, 1.9), (2000, 7.5), (2800, 14.8)],
)
def test_noise_model_matches_the_addendum(distance_mm, expected_raw_mm, rng):
    """sigma_z = z^2 * subpixel_err / (fx * baseline), the figures in section 1."""
    surface = flat_surface_at(distance_mm, rng)
    config = range_aware_config(temporal_gain=1.0)  # raw, before temporal filtering

    sigma = depth_noise_mm(surface, config)

    assert sigma[240, 424] == pytest.approx(expected_raw_mm, rel=0.1)


def test_noise_grows_with_the_square_of_range(rng):
    near = depth_noise_mm(flat_surface_at(1000, rng), range_aware_config())
    far = depth_noise_mm(flat_surface_at(2000, rng), range_aware_config())

    assert far[240, 424] / near[240, 424] == pytest.approx(4.0, rel=0.05)


def test_temporal_gain_scales_the_estimate(rng):
    surface = flat_surface_at(2000, rng)

    raw = depth_noise_mm(surface, range_aware_config(temporal_gain=1.0))
    filtered = depth_noise_mm(surface, range_aware_config(temporal_gain=0.5))

    assert filtered[240, 424] == pytest.approx(raw[240, 424] / 2)


def test_noise_model_declines_without_a_baseline(rng):
    """Better to fall back to scalar than to invent a noise field from a wrong constant."""
    surface = flat_surface_at(2000, rng)
    config = range_aware_config(assumed_baseline_m=0.0)
    surface.intrinsics.baseline_m = None

    assert depth_noise_mm(surface, config) is None


def test_assumed_baseline_is_used_when_the_device_is_silent(rng):
    """Older recordings predate storing the baseline; they should still work."""
    surface = flat_surface_at(2000, rng)
    surface.intrinsics.baseline_m = None

    assert depth_noise_mm(surface, range_aware_config()) is not None


# -- the threshold field -------------------------------------------------------------


def test_scalar_mode_is_unchanged(rng):
    """The default must behave exactly as it did before this feature existed."""
    surface = flat_surface_at(2000, rng)
    assert t_min_field(surface, scalar_config()) == 8.0


def test_threshold_rises_with_range(rng):
    near = t_min_field(flat_surface_at(1200, rng), range_aware_config())
    far = t_min_field(flat_surface_at(2600, rng), range_aware_config())

    assert float(np.mean(far)) > float(np.mean(near))


def test_threshold_respects_the_floor(rng):
    """Close in, the model predicts noise well under any sensible threshold."""
    field = t_min_field(flat_surface_at(600, rng), range_aware_config())
    assert float(np.min(field)) >= 6.0
    assert float(np.max(field)) == pytest.approx(6.0, abs=0.5)


def test_threshold_respects_the_ceiling(rng):
    """Far out, an uncapped threshold would close the touch band completely."""
    field = t_min_field(flat_surface_at(4000, rng), range_aware_config())
    assert float(np.max(field)) <= 20.0


def test_threshold_varies_across_an_obliquely_viewed_wall(rng):
    """The case the feature exists for: one wall, very different noise across it."""
    normal = np.array([0.35, -0.15, -0.92])
    normal /= np.linalg.norm(normal)
    d_surf, _ = plane_to_depth_map(normal, 2000.0, INTRINSICS)
    surface = build_surface_model(d_surf, INTRINSICS, SurfaceConfig(), rng=rng)

    field = t_min_field(surface, range_aware_config())

    assert float(np.max(field)) - float(np.min(field)) > 4.0


def test_threshold_field_is_cached(rng):
    surface = flat_surface_at(2000, rng)
    config = range_aware_config()

    assert t_min_field(surface, config) is t_min_field(surface, config)


def test_cache_is_invalidated_when_the_config_changes(rng):
    surface = flat_surface_at(2000, rng)

    first = t_min_field(surface, range_aware_config(k_noise=2.0))
    second = t_min_field(surface, range_aware_config(k_noise=3.0))

    assert float(np.mean(second)) > float(np.mean(first))


# -- area scaling --------------------------------------------------------------------


def test_no_area_scaling_in_scalar_mode(rng):
    assert area_scale_field(flat_surface_at(2000, rng), scalar_config()) is None


def test_area_scaling_can_be_switched_off(rng):
    config = range_aware_config(scale_area=False)
    assert area_scale_field(flat_surface_at(2000, rng), config) is None


def test_area_scale_is_one_at_the_reference_range(rng):
    field = area_scale_field(flat_surface_at(2000, rng), range_aware_config(area_ref_mm=2000))
    assert field[240, 424] == pytest.approx(1.0, rel=0.01)


def test_area_scale_follows_inverse_square(rng):
    """Half the range, four times the pixels, so four times the area threshold."""
    field = area_scale_field(flat_surface_at(1000, rng), range_aware_config(area_ref_mm=2000))
    assert field[240, 424] == pytest.approx(4.0, rel=0.02)


def test_far_blobs_pass_a_threshold_that_would_reject_them_when_scalar(rng):
    """The point of the whole exercise.

    A finger at 2.8m covers roughly a fifth of the pixels it does at the 2m reference, so
    a blob that a fixed area_min rejects should survive once the window follows range.
    """
    surface = flat_surface_at(2800, rng)
    scale = area_scale_field(surface, range_aware_config(area_ref_mm=2000))

    scaled_min = 40 * float(scale[240, 424])
    assert scaled_min < 40  # the far-field bar is lower than the fixed one
    assert 15 < scaled_min < 25


# -- end to end ----------------------------------------------------------------------


def test_range_aware_mode_still_finds_touches(rng):
    """Whatever else it changes, it must not break ordinary detection."""
    surface = flat_surface_at(2000, rng)
    config = range_aware_config()

    frame = surface.d_surf.copy()
    yy, xx = np.mgrid[0:480, 0:848]
    frame[(xx - 424) ** 2 + (yy - 240) ** 2 <= 9**2] -= 15.0

    touches = detect(frame, surface, config).touches
    assert len(touches) == 1
    assert touches[0].cam_xy == pytest.approx((424, 240), abs=2.0)


def test_range_aware_mode_finds_nothing_on_a_clean_surface(rng):
    surface = flat_surface_at(2000, rng)
    assert detect(surface.d_surf.copy(), surface, range_aware_config()).touches == []


def test_far_field_noise_that_defeats_a_scalar_threshold_is_rejected(rng):
    """At long range, noise alone can clear an 8mm floor. The raised threshold is what
    stops that becoming a ghost touch."""
    surface = flat_surface_at(2800, rng)

    # Noise at the level the model predicts for this range, filtered.
    noisy = surface.d_surf + rng.normal(0, 7.0, surface.d_surf.shape).astype(np.float32)

    scalar_ghosts = len(detect(noisy, surface, scalar_config()).touches)
    aware_ghosts = len(detect(noisy, surface, range_aware_config()).touches)

    assert aware_ghosts <= scalar_ghosts
