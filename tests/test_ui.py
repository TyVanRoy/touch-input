"""UI tests, focused on the parts that can wedge the process.

Rendering correctness is judged by eye; this file covers the lifecycle logic, where a
mistake means an operator at a live event cannot close the program.
"""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from touchwall.config import UIConfig
from touchwall.ui.app import CONTROLLER_WINDOW, UI, Action, FrameStats


@pytest.fixture
def headless_ui(monkeypatch):
    """A UI with the HighGUI calls stubbed, so no windows appear during the run."""
    monkeypatch.setattr(cv2, "namedWindow", lambda *a, **k: None)
    monkeypatch.setattr(cv2, "setMouseCallback", lambda *a, **k: None)
    monkeypatch.setattr(cv2, "destroyWindow", lambda *a, **k: None)
    monkeypatch.setattr(cv2, "destroyAllWindows", lambda *a, **k: None)
    monkeypatch.setattr(cv2, "waitKey", lambda *a, **k: 255)
    return UI(UIConfig())


# -- the close loop ------------------------------------------------------------------


def test_not_closed_before_anything_is_displayed(headless_ui, monkeypatch):
    """A window created but not yet drawn to must not read as closed."""
    monkeypatch.setattr(cv2, "getWindowProperty", lambda *a: 0.0)
    assert headless_ui.window_closed() is False


def test_visible_window_is_not_closed(headless_ui, monkeypatch):
    headless_ui._shown = True
    monkeypatch.setattr(cv2, "getWindowProperty", lambda *a: 1.0)
    assert headless_ui.window_closed() is False


def test_dismissed_window_reads_as_closed(headless_ui, monkeypatch):
    headless_ui._shown = True
    monkeypatch.setattr(cv2, "getWindowProperty", lambda *a: 0.0)
    assert headless_ui.window_closed() is True


def test_destroyed_window_handle_reads_as_closed(headless_ui, monkeypatch):
    """Some builds raise rather than returning 0 once the handle is gone."""
    headless_ui._shown = True

    def boom(*a):
        raise cv2.error("window does not exist")

    monkeypatch.setattr(cv2, "getWindowProperty", boom)
    assert headless_ui.window_closed() is True


def test_closing_the_window_quits_instead_of_reopening_it(headless_ui, monkeypatch):
    """The regression that mattered.

    cv2.imshow silently recreates a window that does not exist, so a closed window used
    to reappear on the very next frame -- an unkillable loop that also defeated Task
    Manager's End Task. show() must detect the closure and quit *before* calling imshow.
    """
    headless_ui._shown = True
    monkeypatch.setattr(cv2, "getWindowProperty", lambda *a: 0.0)

    def must_not_be_called(*a, **k):
        raise AssertionError("imshow ran after the window was closed; it would reopen it")

    monkeypatch.setattr(cv2, "imshow", must_not_be_called)

    event = headless_ui.show(
        depth_mm=np.zeros((480, 848), np.float32),
        detection=None,
        surface=None,
        mapping=None,
        stats=FrameStats(),
        t_min=8.0,
        t_max=35.0,
    )

    assert event.action == Action.QUIT


def test_showing_a_frame_marks_the_ui_as_displayed(headless_ui, monkeypatch):
    monkeypatch.setattr(cv2, "imshow", lambda *a, **k: None)
    monkeypatch.setattr(cv2, "getWindowProperty", lambda *a: 1.0)

    assert headless_ui._shown is False
    headless_ui.show(
        depth_mm=np.zeros((480, 848), np.float32),
        detection=None,
        surface=None,
        mapping=None,
        stats=FrameStats(),
        t_min=8.0,
        t_max=35.0,
    )
    assert headless_ui._shown is True


# -- hotkeys -------------------------------------------------------------------------


@pytest.mark.parametrize(
    "key, expected",
    [
        (ord("q"), Action.QUIT),
        (27, Action.QUIT),
        (ord("p"), Action.RECALIBRATE_PLANE),
        (ord("s"), Action.SAVE_BUNDLE),
        (ord("h"), Action.CALIBRATE_HOMOGRAPHY),
        (255, Action.NONE),
    ],
)
def test_hotkeys(headless_ui, key, expected):
    assert headless_ui._handle_key(key).action == expected


def test_v_toggles_the_view(headless_ui):
    assert headless_ui.view == "height"
    headless_ui._handle_key(ord("v"))
    assert headless_ui.view == "depth"
    headless_ui._handle_key(ord("v"))
    assert headless_ui.view == "height"


def test_m_toggles_the_mask(headless_ui):
    before = headless_ui.show_mask
    headless_ui._handle_key(ord("m"))
    assert headless_ui.show_mask is not before


# -- ROI editor ----------------------------------------------------------------------


def test_r_starts_the_roi_editor(headless_ui):
    headless_ui._handle_key(ord("r"))
    assert headless_ui.roi_editing is True
    assert headless_ui.roi_points == []


def test_clicks_add_corners_and_enter_accepts(headless_ui):
    headless_ui.begin_roi()
    for x, y in [(10, 10), (100, 10), (100, 80), (10, 80)]:
        headless_ui._on_mouse(cv2.EVENT_LBUTTONDOWN, x, y, 0, None)

    event = headless_ui._handle_key(13)

    assert event.action == Action.ROI_UPDATED
    assert event.roi_polygon == [[10, 10], [100, 10], [100, 80], [10, 80]]
    assert headless_ui.roi_editing is False


def test_right_click_undoes_a_corner(headless_ui):
    headless_ui.begin_roi()
    headless_ui._on_mouse(cv2.EVENT_LBUTTONDOWN, 10, 10, 0, None)
    headless_ui._on_mouse(cv2.EVENT_LBUTTONDOWN, 50, 50, 0, None)
    headless_ui._on_mouse(cv2.EVENT_RBUTTONDOWN, 0, 0, 0, None)

    assert headless_ui.roi_points == [[10, 10]]


def test_escape_cancels_the_roi(headless_ui):
    headless_ui.begin_roi()
    headless_ui._on_mouse(cv2.EVENT_LBUTTONDOWN, 10, 10, 0, None)
    headless_ui._handle_key(27)

    assert headless_ui.roi_editing is False
    assert headless_ui.roi_points == []


def test_enter_is_refused_with_too_few_corners(headless_ui):
    """A degenerate polygon would mask off the whole frame."""
    headless_ui.begin_roi()
    headless_ui._on_mouse(cv2.EVENT_LBUTTONDOWN, 10, 10, 0, None)

    assert headless_ui._handle_key(13).action == Action.NONE
    assert headless_ui.roi_editing is True


def test_quit_is_not_triggered_while_editing_the_roi(headless_ui):
    """Esc means 'cancel the ROI' during editing, not 'exit the program'."""
    headless_ui.begin_roi()
    assert headless_ui._handle_key(ord("q")).action == Action.NONE
