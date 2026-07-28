"""Touch detection tests.

Two failure modes matter and they pull in opposite directions: ghosts (detecting nothing)
and dropouts (missing something real). Most of these tests pin one or the other.
"""

from __future__ import annotations

import numpy as np
import pytest

from touchwall.calibration.plane import build_surface_model, roi_mask_from_polygon
from touchwall.config import SurfaceConfig, TouchConfig
from touchwall.detection import detect, height_above_surface

from .conftest import press, press_wedge


# -- the ghost side ------------------------------------------------------------------


def test_clean_surface_produces_nothing(clean_wall, surface, touch_config):
    assert detect(clean_wall, surface, touch_config).touches == []


def test_noisy_surface_produces_nothing(noisy_wall, surface, touch_config):
    """2mm of sensor noise must stay well inside the 8mm floor."""
    assert detect(noisy_wall, surface, touch_config).touches == []


def test_holes_do_not_become_touches(clean_wall, surface, touch_config):
    """A depth of 0 means 'no reading'. Treated as a distance it would look like an
    object jammed against the lens, which is the single easiest way to invent ghosts."""
    frame = clean_wall.copy()
    frame[200:260, 300:380] = 0.0

    assert detect(frame, surface, touch_config).touches == []


def test_a_hovering_hand_is_not_a_touch(clean_wall, surface, touch_config):
    frame = press(clean_wall, (400, 240), height_mm=80.0, radius=20)
    assert detect(frame, surface, touch_config).touches == []


def test_a_body_close_to_the_wall_is_not_a_touch(clean_wall, surface, touch_config):
    """Someone leaning on the wall is huge in area, and area is what rejects them."""
    frame = clean_wall.copy()
    frame[100:400, 200:600] -= 20.0  # inside the band, but 120000 px

    assert detect(frame, surface, touch_config).touches == []


# -- the dropout side ----------------------------------------------------------------


def test_finds_a_single_touch_at_the_right_place(clean_wall, surface, touch_config):
    frame = press(clean_wall, (400, 240))

    touches = detect(frame, surface, touch_config).touches

    assert len(touches) == 1
    assert touches[0].cam_xy == pytest.approx((400, 240), abs=1.5)
    assert touches[0].depth_mm == pytest.approx(15.0, abs=2.0)


def test_finds_five_simultaneous_touches(clean_wall, surface, touch_config):
    spots = [(200, 150), (300, 180), (400, 160), (500, 190), (600, 220)]
    frame = clean_wall
    for spot in spots:
        frame = press(frame, spot)

    touches = detect(frame, surface, touch_config).touches
    assert len(touches) == 5

    found = sorted(t.cam_xy for t in touches)
    for (fx, fy), (sx, sy) in zip(found, sorted(spots)):
        assert np.hypot(fx - sx, fy - sy) < 2.0


def test_touch_survives_the_whole_band(clean_wall, surface, touch_config):
    """Anywhere between t_min and t_max must register, or contacts flicker mid-press."""
    for height in (9.0, 15.0, 25.0, 34.0):
        frame = press(clean_wall, (400, 240), height_mm=height)
        touches = detect(frame, surface, touch_config).touches
        assert len(touches) == 1, f"lost the touch at {height}mm above the surface"


# -- band and area boundaries --------------------------------------------------------


@pytest.mark.parametrize(
    "height_mm, expected",
    [(4.0, 0), (7.0, 0), (9.0, 1), (34.0, 1), (36.0, 0), (60.0, 0)],
)
def test_band_edges(clean_wall, surface, touch_config, height_mm, expected):
    frame = press(clean_wall, (400, 240), height_mm=height_mm)
    assert len(detect(frame, surface, touch_config).touches) == expected


@pytest.mark.parametrize(
    "radius, expected",
    [(2, 0), (3, 0), (5, 1), (20, 1), (24, 0)],  # area = pi*r^2 vs the 40..1500px window
)
def test_area_filter(clean_wall, surface, touch_config, radius, expected):
    frame = press(clean_wall, (400, 240), radius=radius)
    assert len(detect(frame, surface, touch_config).touches) == expected


def test_rejected_blobs_are_counted(clean_wall, surface, touch_config):
    """The debug view shows this count; a mistuned area filter should be visible there."""
    frame = press(clean_wall, (400, 240), radius=2)
    result = detect(frame, surface, touch_config)

    assert result.touches == []
    assert result.rejected >= 1


# -- the oblique-view correction -----------------------------------------------------


def test_contact_point_sits_on_the_fingertip_not_the_finger(clean_wall, surface, touch_config):
    """The reason for the closest-quartile centroid.

    A finger seen obliquely smears into an elongated blob whose plain centroid is halfway
    up the finger. The reported contact point must stay near the tip -- the part actually
    touching the wall.
    """
    tip_y = 240
    frame = press_wedge(clean_wall, (400, tip_y), tip_height_mm=10.0,
                        back_height_mm=34.0, length=40, radius=8)

    touches = detect(frame, surface, touch_config).touches
    assert len(touches) == 1

    _, y = touches[0].cam_xy
    plain_centroid_y = tip_y + 40 / 2

    assert y < plain_centroid_y - 8, "contact point drifted up the finger toward the centroid"
    assert abs(y - tip_y) < 14


def test_reported_height_is_the_contact_height(clean_wall, surface, touch_config):
    """Height should describe the tip, not average the whole finger."""
    frame = press_wedge(clean_wall, (400, 240), tip_height_mm=10.0, back_height_mm=34.0)

    touch = detect(frame, surface, touch_config).touches[0]
    assert touch.depth_mm < 20.0


# -- ROI and borders -----------------------------------------------------------------


def test_blob_entering_from_the_frame_edge_is_rejected(clean_wall, surface, touch_config):
    """An arm crossing into frame is not a fingertip: a fingertip has surface all around it."""
    frame = clean_wall.copy()
    frame[200:240, 0:40] -= 15.0

    assert detect(frame, surface, touch_config).touches == []


def test_border_rejection_can_be_switched_off(clean_wall, surface):
    config = TouchConfig()
    config.reject_border = False

    frame = clean_wall.copy()
    frame[200:240, 0:30] -= 15.0

    assert len(detect(frame, surface, config).touches) == 1


def test_touches_outside_the_roi_are_ignored(clean_wall, intrinsics, touch_config, rng):
    roi = roi_mask_from_polygon(
        [[300, 150], [600, 150], [600, 350], [300, 350]], clean_wall.shape
    )
    model = build_surface_model(clean_wall, intrinsics, SurfaceConfig(), roi, rng=rng)

    inside = press(clean_wall, (450, 250))
    outside = press(clean_wall, (100, 100))

    assert len(detect(inside, model, touch_config).touches) == 1
    assert detect(outside, model, touch_config).touches == []


# -- hover band ----------------------------------------------------------------------


def test_hover_band_is_off_by_default(clean_wall, surface, touch_config):
    frame = press(clean_wall, (400, 240), height_mm=80.0)
    result = detect(frame, surface, touch_config)

    assert result.hovers == []
    assert result.hover_mask is None


def test_hover_band_emits_a_separate_kind(clean_wall, surface):
    config = TouchConfig()
    config.hover_band.enabled = True

    frame = press(clean_wall, (400, 240), height_mm=80.0, radius=12)
    result = detect(frame, surface, config)

    assert result.touches == []
    assert len(result.hovers) == 1
    assert result.hovers[0].kind == "hover"


# -- intermediate arrays -------------------------------------------------------------


def test_height_is_positive_in_front_of_the_surface(clean_wall, surface):
    frame = press(clean_wall, (400, 240), height_mm=15.0)
    height, valid = height_above_surface(frame, surface)

    assert height[240, 400] == pytest.approx(15.0, abs=0.5)
    assert valid[240, 400]


def test_invalid_pixels_have_zero_height(clean_wall, surface):
    frame = clean_wall.copy()
    frame[100:120, 100:120] = 0.0

    height, valid = height_above_surface(frame, surface)

    assert not valid[110, 110]
    assert height[110, 110] == 0.0
