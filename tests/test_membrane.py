"""Membrane rig: spatial high-pass and dent detection (addendum section 4, milestone M8).

The acceptance criterion is that dents are recovered accurately *while the whole membrane
is moving*, because at a rave the subwoofers will make the fabric breathe continuously.
No fabric has been stretched yet; this validates the algorithm before the hardware exists,
which is the cheapest possible test of the idea.
"""

from __future__ import annotations

import numpy as np
import pytest

from touchwall.config import MembraneConfig
from touchwall.membrane import (
    MembraneSurface,
    build_membrane_surface,
    dent_pressure,
    detect_dents,
)

from .conftest import bass_mode, dent


@pytest.fixture
def surface(flat_membrane, membrane_intrinsics) -> MembraneSurface:
    return build_membrane_surface(flat_membrane, membrane_intrinsics, MembraneConfig())


@pytest.fixture
def config() -> MembraneConfig:
    return MembraneConfig()


def found_at(result, x: float, y: float, tolerance_px: float = 6.0):
    """The candidate nearest a known dent centre, if anything landed near it."""
    near = [
        c for c in result.candidates
        if np.hypot(c.cam_xy[0] - x, c.cam_xy[1] - y) < tolerance_px
    ]
    return near[0] if near else None


# -- the spatial high-pass -----------------------------------------------------------


def test_a_relaxed_membrane_reads_as_flat(surface, flat_membrane):
    signal, _ = surface.height_field(flat_membrane)
    assert np.abs(signal).max() < 0.5


def test_bass_breathing_is_removed(surface, flat_membrane):
    """The central claim of the rig. A membrane moving +/-20mm as a whole must not
    register as a touch anywhere.

    Judged over the trusted region only. Within a blur radius of the frame edge the
    baseline is estimated from reflected data and the residual is several times worse --
    which is precisely why that margin is excluded rather than believed.
    """
    breathing = flat_membrane - bass_mode(flat_membrane.shape, amplitude_mm=20.0)

    signal, valid = surface.height_field(breathing)

    # 20mm of global motion must survive the high-pass as almost nothing.
    assert np.abs(signal[valid]).max() < 3.0


def test_the_untrusted_margin_is_where_the_residual_lives(surface, flat_membrane):
    """Documents why the margin exists, and fails if the edge ever stops being the
    problem -- at which point the exclusion could be relaxed."""
    breathing = flat_membrane - bass_mode(flat_membrane.shape, amplitude_mm=20.0)
    signal, valid = surface.height_field(breathing)

    assert np.abs(signal[~valid]).max() > np.abs(signal[valid]).max()


def test_bass_breathing_produces_no_touches(surface, flat_membrane, config):
    """A whole-screen false touch on every kick drum is the failure this prevents."""
    for phase in np.linspace(0, 2 * np.pi, 8):
        breathing = flat_membrane - bass_mode(flat_membrane.shape, 20.0, phase=phase)
        assert detect_dents(breathing, surface, config).candidates == []


def test_a_dent_survives_the_high_pass(surface, flat_membrane):
    """The other half: removing the global shape must not remove the finger."""
    pressed = dent(flat_membrane, (400, 240), depth_mm=12.0)

    signal, _ = surface.height_field(pressed)

    assert signal[240, 400] > 10.0  # nearly all of the 12mm dent is retained


def test_high_pass_has_no_temporal_lag(surface, flat_membrane, config):
    """A dent is found on the very first frame it appears, mid-bass-transient.

    A temporal background model would need several frames to settle and would lag every
    bass transient by its window length. This is why the separation is spatial.
    """
    breathing = flat_membrane - bass_mode(flat_membrane.shape, 20.0, phase=1.3)
    pressed = dent(breathing, (400, 240), depth_mm=12.0)

    assert found_at(detect_dents(pressed, surface, config), 400, 240) is not None


def test_a_held_touch_does_not_dissolve(surface, flat_membrane, config):
    """A temporal-adaptive baseline would slowly absorb a stationary contact. A spatial
    one cannot, however long the finger stays put."""
    pressed = dent(flat_membrane, (400, 240), depth_mm=12.0)

    for _ in range(120):  # four seconds at 30fps
        assert found_at(detect_dents(pressed, surface, config), 400, 240) is not None


# -- localization accuracy (the M8 acceptance number) --------------------------------


def mm_per_px(surface: MembraneSurface) -> float:
    return float(np.mean(surface.rest_depth)) / surface.intrinsics.fx


@pytest.mark.parametrize("x, y", [(200, 150), (400, 240), (620, 330), (300, 400)])
def test_dent_localization_is_sub_3mm(surface, flat_membrane, config, x, y):
    """M8: recover dents to better than 3mm with a bass mode running.

    Parabola fitting on a smooth analytic bump should localize well below the pixel
    footprint, which the addendum predicts will beat the front rig.
    """
    breathing = flat_membrane - bass_mode(flat_membrane.shape, 20.0, phase=0.6)
    pressed = dent(breathing, (x, y), depth_mm=12.0)

    found = found_at(detect_dents(pressed, surface, config), x, y)
    assert found is not None, "dent not detected at all"

    error_px = np.hypot(found.cam_xy[0] - x, found.cam_xy[1] - y)
    assert error_px * mm_per_px(surface) < 3.0


def test_localization_is_sub_pixel(surface, flat_membrane, config):
    """Without the parabola refinement this would be limited to whole pixels."""
    pressed = dent(flat_membrane, (400, 240), depth_mm=12.0)
    found = found_at(detect_dents(pressed, surface, config), 400, 240)

    assert found is not None
    assert found.cam_xy[0] != int(found.cam_xy[0]) or found.cam_xy[1] != int(found.cam_xy[1])


def test_multiple_dents_are_resolved(surface, flat_membrane, config):
    spots = [(180, 150), (330, 200), (480, 260), (620, 320), (700, 180)]
    pressed = flat_membrane
    for spot in spots:
        pressed = dent(pressed, spot, depth_mm=12.0)

    result = detect_dents(pressed, surface, config)

    assert len(result.candidates) == 5
    for spot in spots:
        assert found_at(result, *spot) is not None, f"missed the dent at {spot}"


def test_nearby_dents_do_not_merge(surface, flat_membrane, config):
    """Two fingers close enough that their dents overlap must stay two peaks."""
    pressed = dent(dent(flat_membrane, (400, 240)), (438, 240))

    result = detect_dents(pressed, surface, config)

    assert len(result.candidates) == 2


# -- thresholds and pressure ---------------------------------------------------------


def test_a_shallow_dent_is_ignored(surface, flat_membrane, config):
    """Below t_dent_on is the fabric rippling, not a press."""
    assert detect_dents(dent(flat_membrane, (400, 240), depth_mm=1.5), surface, config).candidates == []


def test_deeper_dents_report_more_pressure(surface, flat_membrane, config):
    light = detect_dents(dent(flat_membrane, (400, 240), depth_mm=11.0), surface, config)
    hard = detect_dents(dent(flat_membrane, (400, 240), depth_mm=22.0), surface, config)

    assert dent_pressure(light.candidates[0].depth_mm, config) < dent_pressure(
        hard.candidates[0].depth_mm, config
    )


def test_pressure_is_bounded(config):
    assert dent_pressure(-5.0, config) == 0.0
    assert dent_pressure(1000.0, config) == 1.0


def test_pressure_reaches_full_scale_at_the_calibrated_depth(config):
    assert dent_pressure(config.dent_full_scale_mm, config) == pytest.approx(1.0)


# -- surface plumbing ----------------------------------------------------------------


def test_baseline_width_scales_with_camera_distance(flat_membrane, membrane_intrinsics):
    """200mm on the fabric is a different number of pixels at a different range."""
    near = build_membrane_surface(
        np.full_like(flat_membrane, 1000.0), membrane_intrinsics, MembraneConfig()
    )
    far = build_membrane_surface(
        np.full_like(flat_membrane, 2000.0), membrane_intrinsics, MembraneConfig()
    )

    assert near.baseline_sigma_px > far.baseline_sigma_px * 1.8


def test_membrane_satisfies_the_surface_protocol(surface):
    from touchwall.calibration.base import Surface

    assert isinstance(surface, Surface)


def test_holes_are_excluded(surface, flat_membrane, config):
    """Depth 0 means no measurement, here as everywhere."""
    holed = flat_membrane.copy()
    holed[200:260, 300:380] = 0.0

    _, valid = surface.height_field(holed)
    assert not valid[230, 340]


def test_dents_at_the_border_are_rejected(surface, flat_membrane, config):
    """The frame edge is where the fabric meets the frame, not where fingers press."""
    pressed = dent(flat_membrane, (3, 240), depth_mm=12.0)
    assert found_at(detect_dents(pressed, surface, config), 3, 240) is None
