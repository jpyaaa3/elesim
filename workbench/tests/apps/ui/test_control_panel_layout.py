from __future__ import annotations

import math
from types import SimpleNamespace

import pytest

from elesim_protocol import CAPABILITY_GO2_SIT, ControlU
from elesim_ui import control_panel
from elesim_ui.panels import go2
from elesim_ui.panels.go2 import (
    _draw_posture,
    _respawn_blocks_teleop,
    _send_go2_velocity,
    _stop_go2,
)
from elesim_ui.panels import visual_servoing
from workbench.tools.ui_preview import preview_panel


def test_go2_idle_keys_avoid_focus_roundtrips_but_presses_require_focus(monkeypatch):
    window = object()
    panel = SimpleNamespace(_glfw_window=window)
    state = SimpleNamespace(pressed=False, focused=False, want_text_input=False)
    queries = []

    def focus(handle, attribute):
        queries.append((handle, attribute))
        return go2.glfw.TRUE if state.focused else go2.glfw.FALSE

    monkeypatch.setattr(go2.glfw, "get_window_attrib", focus)
    monkeypatch.setattr(go2.glfw, "get_key", lambda *_: int(state.pressed))
    monkeypatch.setattr(go2.imgui, "get_io", lambda: state)
    assert not go2._key_down(panel, go2.glfw.KEY_W)
    assert not queries
    state.pressed = True
    assert not go2._key_down(panel, go2.glfw.KEY_W)
    state.focused = state.want_text_input = True
    assert not go2._key_down(panel, go2.glfw.KEY_W)
    state.want_text_input = False
    assert go2._key_down(panel, go2.glfw.KEY_W)
    assert queries == [(window, go2.glfw.FOCUSED)] * 3


@pytest.mark.parametrize("acknowledged", [True, False], ids=["matched", "grace-expired"])
def test_control_slider_draft_survives_delayed_remote_snapshot(monkeypatch, acknowledged) -> None:
    now = [10.]
    monkeypatch.setattr(control_panel, "time", SimpleNamespace(monotonic=lambda: now[0]))
    sent: list[dict[str, float]] = []
    panel = object.__new__(control_panel.ControlPanel)
    panel._control_u_draft = None
    panel._control_u_dirty = False
    panel._control_u_dragging = False
    panel._control_u_last_change_at = 0.0
    panel._control_u_last_send_at = 0.0
    panel._control_u_pending = {}
    panel._control_u_send_period_s = 1.0 / 30.0
    panel.service = type(
        "Service",
        (),
        {"apply_partial_control_u": lambda _self, value: sent.append(dict(value))},
    )()

    assert panel.sync_control_u_draft(ControlU(10.0, 20.0, 30.0, 40.0))["roll"] == 20.0
    panel.update_control_u_draft({"roll": 55.0})

    # The snapshot still contains the old value, but the thumb must remain at
    # the locally dragged value until the asynchronous command catches up.
    assert panel.sync_control_u_draft(ControlU(10.0, 20.0, 30.0, 40.0))["roll"] == 55.0
    panel.flush_control_u_draft(force=True)
    assert sent == [{"roll": 55.0}]
    now[0] += .5
    external = ControlU(10., 25., 30., 40.)
    assert panel.sync_control_u_draft(external)["roll"] == 55.
    if acknowledged:
        panel.sync_control_u_draft(ControlU(10., 55., 30., 40.))
    else:
        now[0] += .51
    assert panel.sync_control_u_draft(external)["roll"] == 25.
    panel.flush_control_u_draft(force=True)
    assert len(sent) == 1


def test_go2_teleop_is_rate_limited_and_stop_is_edge_triggered(monkeypatch) -> None:
    now = [10.]
    monkeypatch.setattr(go2, "time", SimpleNamespace(monotonic=lambda: now[0]))
    sent: list[dict[str, float]] = []
    panel = object.__new__(control_panel.ControlPanel)
    panel._go2_send_period_s = 1.0
    panel._go2_last_command_at = -1.0
    panel._go2_was_active = False
    panel._go2_stop_sent = False
    panel.service = type(
        "Service",
        (),
        {"send_go2_velocity": lambda _self, **value: sent.append(dict(value))},
    )()

    assert _send_go2_velocity(panel, vx=0.2, vy=0.0, wz=0.0)
    now[0] = 10.99
    assert not _send_go2_velocity(panel, vx=0.2, vy=0.0, wz=0.0)
    now[0] = 11.
    assert _send_go2_velocity(panel, vx=0.1, vy=0.0, wz=0.0)
    _stop_go2(panel)
    _stop_go2(panel)

    assert sent == [
        {"vx": 0.2, "vy": 0.0, "wz": 0.0},
        {"vx": 0.1, "vy": 0.0, "wz": 0.0},
        {"vx": 0.0, "vy": 0.0, "wz": 0.0},
    ]


def test_respawn_blocks_held_teleop_until_all_motion_inputs_are_released() -> None:
    panel = SimpleNamespace(
        _go2_respawn_blocked=True,
        _go2_was_active=True,
        _go2_stop_sent=False,
    )

    assert _respawn_blocks_teleop(panel, active=True, key_stop=False) is True
    assert panel._go2_respawn_blocked is True
    assert panel._go2_was_active is False
    assert panel._go2_stop_sent is True

    assert _respawn_blocks_teleop(panel, active=False, key_stop=False) is False
    assert panel._go2_respawn_blocked is False


def test_latched_go2_fault_stops_teleop_without_polling_held_keys(monkeypatch):
    sent = []
    panel = SimpleNamespace(_host_state=SimpleNamespace(go2_controller_fault='touchdown timeout'),
        _go2_stop_sent=False,_go2_was_active=True,_go2_last_command_at=0.,
        service=SimpleNamespace(active_endpoint="sim", available_endpoints=[], send_go2_velocity=lambda **v:sent.append(v)))
    monkeypatch.setattr(go2, '_key_down', lambda *_:pytest.fail('faulted teleop polled held keys'))
    assert not go2.update_go2_input(panel, 280.)
    assert sent == [dict(vx=0.,vy=0.,wz=0.)]


@pytest.mark.parametrize("supports_sit", (False, True))
def test_go2_posture_keeps_three_buttons_and_gates_sit(monkeypatch, supports_sit) -> None:
    labels = []
    sent = []
    alpha = [1.0]
    monkeypatch.setattr(
        go2,
        "imgui",
        SimpleNamespace(
            same_line=lambda: None,
            STYLE_ALPHA=0,
            get_style=lambda: SimpleNamespace(alpha=alpha[-1], item_spacing=(8., 4.)),
            push_style_var=lambda _, value: alpha.append(value),
            pop_style_var=alpha.pop,
        ),
    )

    def click_sit(_panel, label, width):
        labels.append((label, width, alpha[-1]))
        return label == "Sit##go2_sit_down"

    monkeypatch.setattr(go2, "_button", click_sit)
    panel = SimpleNamespace(
        service=SimpleNamespace(
            send_go2_sport_pose=lambda pose: sent.append(pose),
            active_endpoint="robot" if supports_sit else "sim",
            available_endpoints=[
                {"endpoint_id": "robot", "capabilities": [CAPABILITY_GO2_SIT]},
                {"endpoint_id": "sim", "capabilities": []},
            ],
        ),
    )

    _draw_posture(panel, 260.0)

    assert [label for label, _, _ in labels] == [
        "Stand##go2_stand_up", "Lie##go2_stand_down", "Sit##go2_sit_down",
    ]
    assert sum(width for _, width, _ in labels) + 16 == pytest.approx(260)
    assert (labels[-1][2] == 1.0) == supports_sit
    assert alpha == [1.0]
    assert sent == (["sit_down"] if supports_sit else [])


@pytest.mark.parametrize(("label", "pose"), (
    ("Stand##go2_stand_up", "stand_up"),
    ("Sit##go2_sit_down", "sit_down"),
    ("Lie##go2_stand_down", "stand_down"),
))
def test_go2_posture_buttons_send_only_the_selected_pose(monkeypatch, label, pose) -> None:
    sent: list[tuple[str, object]] = []
    monkeypatch.setattr(
        go2,
        "imgui",
        SimpleNamespace(same_line=lambda: None, text_disabled=lambda _text: None),
    )
    monkeypatch.setattr(
        go2,
        "_button",
        lambda _panel, candidate, _width: candidate == label,
    )
    panel = SimpleNamespace(
        _host_state=SimpleNamespace(go2_sport_pose=""),
        _go2_was_active=True,
        service=SimpleNamespace(
            active_endpoint="robot",
            available_endpoints=[{"endpoint_id": "robot", "capabilities": [CAPABILITY_GO2_SIT]}],
            send_go2_velocity=lambda **kwargs: sent.append(("velocity", kwargs)),
            send_go2_sport_pose=lambda **kwargs: sent.append(("pose", kwargs)),
        ),
    )

    _draw_posture(panel, 260.0)

    assert sent == [("pose", {"pose": pose})]
    assert not panel._go2_was_active


def test_mock_object_section_remains_visible_without_a_sim_session(monkeypatch) -> None:
    messages = []
    panel, _ = preview_panel()
    panel._sim_view = None
    monkeypatch.setattr(visual_servoing, '_title', lambda *_: None)
    monkeypatch.setattr(visual_servoing, '_next', lambda *_: None)
    monkeypatch.setattr(visual_servoing, 'imgui', SimpleNamespace(
        text_wrapped=messages.append, spacing=lambda: None))
    visual_servoing._scene(panel.servoing,panel.servoing.view())
    assert any('unavailable' in value for value in messages)


@pytest.mark.parametrize("keys,expected", [
    (("KEY_W","KEY_D"), dict(vx=.15,vy=-.1,wz=0.)),
    (("KEY_LEFT_SHIFT","KEY_W"), dict(vx=.15,vy=0.,wz=0.)),
    (("KEY_RIGHT_SHIFT","KEY_S"), dict(vx=-.15,vy=0.,wz=0.)),
    *(((modifier,key),dict(vx=0.,vy=0.,wz=0.,shift=direction))
      for modifier in ("KEY_LEFT_CONTROL","KEY_RIGHT_CONTROL")
      for key,direction in (("KEY_W","forward"),("KEY_S","backward"),("KEY_A","left"),("KEY_D","right"))),
])
def test_keyboard_walk_and_fixed_displacement_commands(monkeypatch,keys,expected):
    from elesim_ui.panels import go2
    sent = []
    panel = SimpleNamespace(_go2_teleop_vx_mps=.15, _go2_teleop_vy_mps=.1,
                            _go2_teleop_wz_radps=.8, _go2_was_active=False, _go2_stop_sent=True,
                            service=SimpleNamespace(active_endpoint="sim", available_endpoints=[], send_go2_velocity=lambda **v:sent.append(v)))
    monkeypatch.setattr(go2, '_key_down',lambda _,key:key in {getattr(go2.glfw,k) for k in keys})
    monkeypatch.setattr(go2, '_shape_button',lambda *args,force_active,**kwargs:(False,force_active))
    monkeypatch.setattr(go2, '_center_next_item',lambda *_:None)
    monkeypatch.setattr(go2, '_style_spacing_x',lambda:2.)
    for name in ('begin_group','end_group','dummy','same_line'):
        monkeypatch.setattr(go2.imgui,name,lambda *args:None)
    assert go2.update_go2_input(panel,280.)
    assert sent == [expected]


def test_mouse_ctrl_applies_to_one_direction_press(monkeypatch):
    sent = []
    panel = SimpleNamespace(_go2_teleop_vx_mps=.15, _go2_teleop_vy_mps=.1,
                            _go2_teleop_wz_radps=.8, _go2_was_active=False,
                            _go2_stop_sent=True, service=SimpleNamespace(
                                active_endpoint="sim", available_endpoints=[], send_go2_velocity=lambda **v: sent.append(v)))
    mouse = "ctrl"

    def button(_panel, kind, *_args, force_active, **kwargs):
        return kind == mouse, force_active or kind == mouse

    monkeypatch.setattr(go2, "_shape_button", button)
    monkeypatch.setattr(go2, "_center_next_item", lambda *_: None)
    monkeypatch.setattr(go2, "_style_spacing_x", lambda: 2.)
    for name in ("begin_group", "end_group", "dummy", "same_line"):
        monkeypatch.setattr(go2.imgui, name, lambda *args: None)
    assert not go2.update_go2_input(panel, 280.)
    assert sent == []
    mouse = "up"
    assert go2.update_go2_input(panel, 280.)
    assert sent[-1] == dict(vx=0., vy=0., wz=0., shift="forward")
    mouse = None
    assert not go2.update_go2_input(panel, 280.)
    assert sent[-1] == dict(vx=0., vy=0., wz=0.)
    mouse = "up"
    assert go2.update_go2_input(panel, 280.)
    assert sent[-1] == dict(vx=.15, vy=0., wz=0.)


@pytest.mark.parametrize("stop", ["mouse", "space", "ctrl_release"])
def test_stop_cannot_turn_back_into_walk_with_direction_held(monkeypatch, stop):
    sent = []
    keys = {go2.glfw.KEY_W}
    if stop == "ctrl_release":
        keys.add(go2.glfw.KEY_LEFT_CONTROL)
    panel = SimpleNamespace(_go2_teleop_vx_mps=.15, _go2_teleop_vy_mps=.1,
                            _go2_teleop_wz_radps=.8, _go2_was_active=False,
                            _go2_stop_sent=True, service=SimpleNamespace(
                                active_endpoint="sim", available_endpoints=[], send_go2_velocity=lambda **v: sent.append(v)))
    mouse_stop = False

    def button(_panel, kind, *_args, force_active, **kwargs):
        return False, force_active or (kind == "stop" and mouse_stop)

    monkeypatch.setattr(go2, "_key_down", lambda _, key: key in keys)
    monkeypatch.setattr(go2, "_shape_button", button)
    monkeypatch.setattr(go2, "_center_next_item", lambda *_: None)
    monkeypatch.setattr(go2, "_style_spacing_x", lambda: 2.)
    for name in ("begin_group", "end_group", "dummy", "same_line"):
        monkeypatch.setattr(go2.imgui, name, lambda *args: None)
    assert go2.update_go2_input(panel, 280.)
    mouse_stop = stop == "mouse"
    keys.discard(go2.glfw.KEY_LEFT_CONTROL)
    if stop == "space":
        keys.add(go2.glfw.KEY_SPACE)
    assert not go2.update_go2_input(panel, 280.)
    mouse_stop = False
    keys.discard(go2.glfw.KEY_SPACE)
    assert not go2.update_go2_input(panel, 280.)
    assert len(sent) == 2 and sent[-1] == dict(vx=0., vy=0., wz=0.)
    keys.clear()
    assert not go2.update_go2_input(panel, 280.)
    keys.add(go2.glfw.KEY_W)
    assert go2.update_go2_input(panel, 280.)
    assert sent[-1] == dict(vx=.15, vy=0., wz=0.)


@pytest.mark.parametrize("size", [36, 56, 67.2])
@pytest.mark.parametrize("kind", ["toggle_pose", "sit"])
def test_go2_icon_legs_have_equal_segments(monkeypatch, size, kind):
    legs = []
    monkeypatch.setattr(go2, "_draw_stroked_polyline",
                        lambda _, points, *args: legs.append(points))
    draw = SimpleNamespace(path_arc_to=lambda *args: None, path_fill_convex=lambda *_: None,
                           add_circle_filled=lambda *args: None)
    go2._draw_pad_icon(draw, kind, 10, 20, size, 1, 0)
    assert len(legs) == 2
    for joint, knee, foot in legs:
        assert math.dist(joint, knee) == pytest.approx(math.dist(knee, foot))
    assert legs[0][-1][1] == pytest.approx(legs[1][-1][1])


@pytest.mark.parametrize("supports_sit", [False, True])
def test_go2_pose_keys_and_mouse_share_toggle(monkeypatch, supports_sit):
    sent = []
    panel = SimpleNamespace(
        _go2_was_active=False, _go2_stop_sent=True,
        service=SimpleNamespace(
            active_endpoint="target",
            available_endpoints=[{"endpoint_id": "target", "capabilities":
                                  [CAPABILITY_GO2_SIT] if supports_sit else []}],
            send_go2_sport_pose=lambda pose: sent.append(pose),
        ),
    )
    keys = set()
    mouse = None
    monkeypatch.setattr(go2, "_key_down", lambda _, key: key in keys)
    selected = {}

    def button(_, kind, *args, force_active, **kwargs):
        if "selected" in kwargs:
            selected[kwargs["text"]] = kwargs["selected"]
        return mouse == kind, force_active

    monkeypatch.setattr(go2, "_shape_button", button)
    monkeypatch.setattr(go2, "_center_next_item", lambda *_: None)
    monkeypatch.setattr(go2, "_style_spacing_x", lambda: 2.)
    for name in ("begin_group", "end_group", "dummy", "same_line"):
        monkeypatch.setattr(go2.imgui, name, lambda *args: None)

    def press(key):
        keys.add(key)
        for _ in range(3):
            go2.update_go2_input(panel, 280.)
        keys.clear()
        go2.update_go2_input(panel, 280.)

    keys.add(go2.glfw.KEY_LEFT_CONTROL)
    press(go2.glfw.KEY_C)
    assert not sent
    assert selected == {"C": False, "Z": False}
    press(go2.glfw.KEY_C)
    assert selected == {"C": True, "Z": False}
    press(go2.glfw.KEY_C)
    assert sent == ["stand_down", "stand_up"]
    assert selected == {"C": False, "Z": False}
    press(go2.glfw.KEY_Z)
    assert selected == {"C": False, "Z": supports_sit}
    press(go2.glfw.KEY_Z)
    assert selected == {"C": False, "Z": False}
    press(go2.glfw.KEY_Z)
    mouse = "toggle_pose"
    go2.update_go2_input(panel, 280.)
    mouse = "sit"
    go2.update_go2_input(panel, 280.)
    assert selected == {"C": True, "Z": False}
    mouse = None
    go2.update_go2_input(panel, 280.)
    assert selected == {"C": not supports_sit, "Z": supports_sit}
    assert sent[2:] == (["sit_down", "stand_up", "sit_down", "stand_down", "sit_down"]
                        if supports_sit else ["stand_down"])
