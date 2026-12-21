from __future__ import annotations

import math
from dataclasses import dataclass
from types import SimpleNamespace

import pytest

import elesim_ui.sim_view as sim_view

from elesim_ui.sim_view import (
    OBSERVER_ASPECT,
    _center_crop_uv,
    _genesis_scroll_zoom_delta,
    _fit_aspect_size,
    _mouse_delta_xy,
    _orient_stream_uv,
    _pip_rect,
    _scene_grab_delta,
)


@pytest.mark.parametrize("wslg", [False, True])
def test_texture_upload_matches_bgr_and_skips_unchanged_versions(monkeypatch, wslg):
    from unittest.mock import Mock
    import numpy as np

    if wslg:
        pytest.importorskip("av")
    monkeypatch.setenv("ELESIM_UI_GRAPHICS_BACKEND", "wslg" if wslg else "native")
    gl = Mock()
    gl.glGenTextures.return_value = 31
    monkeypatch.setattr(sim_view, "GL", gl)
    view = sim_view.SimView()
    for i, width in enumerate((64, 64, 46, 1281)):
        bgr = np.random.default_rng(i).integers(0, 256, (16, width, 3), np.uint8)
        bgr.setflags(write=False)
        assert view._upload("observer", bgr, width, 16, version=i) == 31
        assert view._upload("observer", None, width, 16, version=i) == 31
        upload = gl.glTexSubImage2D if i == 1 else gl.glTexImage2D
        pixel_format, pixel_type, pixels = upload.call_args.args[-3:]
        assert pixel_type == gl.GL_UNSIGNED_BYTE
        if wslg:
            assert pixel_format == gl.GL_RGBA
            np.testing.assert_array_equal(pixels[:, :, 2::-1], bgr)
            assert (pixels[:, :, 3] == 255).all()
        else:
            assert pixel_format == gl.GL_BGR and pixels is bgr
    assert gl.glTexImage2D.call_count == 3
    assert gl.glTexSubImage2D.call_count == 1
    view.close()
    assert not view._reformatters


@dataclass
class ImGuiVector:
    x: float
    y: float


def test_mouse_delta_accepts_imgui_vector_without_indexing_it() -> None:
    assert _mouse_delta_xy(ImGuiVector(3.5, -2.0)) == (3.5, -2.0)


def test_mouse_delta_accepts_tuple_and_rejects_unknown_shapes() -> None:
    assert _mouse_delta_xy((1, 2)) == (1.0, 2.0)
    assert _mouse_delta_xy(None) == (0.0, 0.0)


def test_camera_drag_uses_scene_grab_direction() -> None:
    assert _scene_grab_delta(100.0, -50.0, width=1000.0, height=500.0) == (
        -0.1,
        0.1,
    )


@pytest.mark.parametrize("drag, command", [(2, "pan"), (0, "orbit")])
def test_observer_drag_sends_only_the_selected_command(monkeypatch, drag, command) -> None:
    sent = []
    view = sim_view.SimView.__new__(sim_view.SimView)
    view.session = SimpleNamespace(
        send_command=lambda name, arguments: sent.append((name, arguments))
    )
    io = SimpleNamespace(mouse_delta=(20., -10.), mouse_wheel=0.)
    monkeypatch.setattr(sim_view.imgui, "get_io", lambda: io)
    monkeypatch.setattr(sim_view.imgui, "is_mouse_dragging", lambda button: button == drag)

    view._handle_observer_input(width=200., height=100.)

    assert sent == [(command, {"dx": -.1, "dy": .1})]


def test_hand_eye_operator_view_compensates_the_rolled_mount() -> None:
    uv = (0.1, 0.2, 0.9, 0.8)

    assert _orient_stream_uv("observer", uv) == uv
    assert _orient_stream_uv("hand_eye_preview", uv) == (0.9, 0.8, 0.1, 0.2)


def test_genesis_wheel_zoom_uses_the_pinned_ninety_percent_ratio() -> None:
    # ObserverCamera scales the radius by exp(1.5 * delta).
    assert math.exp(1.5 * _genesis_scroll_zoom_delta(1.)) == pytest.approx(.9)
    assert math.exp(1.5 * _genesis_scroll_zoom_delta(-1.)) == pytest.approx(1/.9)
    assert _genesis_scroll_zoom_delta(0.0) == 0.0


def test_observer_display_is_fitted_to_genesis_four_by_three() -> None:
    width, height = _fit_aspect_size(960.0, 300.0, OBSERVER_ASPECT)

    assert width == 400.0
    assert height == 300.0
    assert width / height == OBSERVER_ASPECT


def test_fixed_observer_ratio_center_crops_non_four_by_three_source() -> None:
    uv0_x, uv0_y, uv1_x, uv1_y = _center_crop_uv(1920, 1080, OBSERVER_ASPECT)

    assert uv0_y == 0.0
    assert uv1_y == 1.0
    assert uv0_x > 0.0
    assert uv1_x < 1.0
    assert (uv1_x - uv0_x) / (uv1_y - uv0_y) == 1080 / 1440


def test_hand_eye_pip_is_inside_observer_at_upper_right() -> None:
    x0, y0, x1, y1 = _pip_rect((10.0, 20.0, 810.0, 620.0), source_aspect=OBSERVER_ASPECT)

    assert x0 > 10.0
    assert y0 > 20.0
    assert x1 < 810.0
    assert y1 < 620.0
    assert x1 > x0
    assert y1 > y0
    assert x1 == 798.0
    assert y0 == 32.0
