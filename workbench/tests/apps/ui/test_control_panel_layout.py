from __future__ import annotations

from types import SimpleNamespace

import pytest

from elesim_protocol import CAPABILITY_GO2_SIT, ControlU, MockObjectStatePayload, SimulationStatusPayload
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


def test_control_slider_draft_survives_delayed_remote_snapshot() -> None:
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


def test_go2_teleop_is_rate_limited_and_stop_is_edge_triggered() -> None:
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
    assert not _send_go2_velocity(panel, vx=0.2, vy=0.0, wz=0.0)
    _stop_go2(panel)
    _stop_go2(panel)

    assert sent == [
        {"vx": 0.2, "vy": 0.0, "wz": 0.0},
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
        service=SimpleNamespace(send_go2_velocity=lambda **v:sent.append(v)))
    monkeypatch.setattr(go2, '_key_down', lambda *_:pytest.fail('faulted teleop polled held keys'))
    assert not go2._draw_teleop_pad(panel, 280.)
    assert sent == [dict(vx=0.,vy=0.,wz=0.)]


@pytest.mark.parametrize("supports_sit", (False, True))
def test_go2_posture_shows_sit_only_for_the_capable_control_target(monkeypatch, supports_sit) -> None:
    labels: list[str] = []
    disabled: list[str] = []
    monkeypatch.setattr(
        go2,
        "imgui",
        SimpleNamespace(
            same_line=lambda: None,
            text_disabled=lambda text: disabled.append(str(text)),
        ),
    )
    monkeypatch.setattr(
        go2,
        "_button",
        lambda _panel, label, _width: labels.append(str(label)) or False,
    )
    panel = SimpleNamespace(
        service=SimpleNamespace(
            active_endpoint="robot" if supports_sit else "sim",
            available_endpoints=[
                {"endpoint_id": "robot", "capabilities": [CAPABILITY_GO2_SIT]},
                {"endpoint_id": "sim", "capabilities": []},
            ],
        ),
    )

    _draw_posture(panel, 260.0)

    expected = ["Stand (Lock)##go2_stand_up", "Lie Down##go2_stand_down"]
    if supports_sit:
        expected.insert(1, "Sit##go2_sit_down")
    assert labels == expected
    assert disabled == []


@pytest.mark.parametrize(("label", "pose"), (
    ("Stand (Lock)##go2_stand_up", "stand_up"),
    ("Sit##go2_sit_down", "sit_down"),
    ("Lie Down##go2_stand_down", "stand_down"),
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


def test_mock_object_panel_keeps_spawn_authority_separate_from_hug_motion() -> None:
    panel, cache = preview_panel(scenario='ready')
    c, session = panel.servoing, panel._sim_view.session
    commands = []
    session.send_command = lambda name,args=None: commands.append((name,args)) or 'spawn-a'
    c.asset_id = 'demo_box'
    assert c.perform('spawn')
    session.snapshot.last_result = SimpleNamespace(request_id='spawn-a',ok=True,reason='spawned')
    c.refresh()
    assert c.perform('compute_hug')
    cache.requests[-1][1]['on_result']({'solution_id':'solution-a'})
    assert c.perform('execute_hug')
    assert commands == [('spawn_mock_object',dict(asset_id='demo_box',
        position=[.5,0.,.4],euler_deg=[0.,0.,0.]))]
    assert [request[0][1:] for request in cache.requests] == [
        ('compute_mock_hug',),('execute_mock_hug','solution-a')]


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
                            _go2_was_active=False, _go2_stop_sent=True,
                            service=SimpleNamespace(send_go2_velocity=lambda **v:sent.append(v)))
    monkeypatch.setattr(go2, '_key_down',lambda _,key:key in {getattr(go2.glfw,k) for k in keys})
    monkeypatch.setattr(go2, '_shape_button',lambda *args,force_active:(False,force_active))
    monkeypatch.setattr(go2, '_center_next_item',lambda *_:None)
    monkeypatch.setattr(go2, '_style_spacing_x',lambda:2.)
    for name in ('begin_group','end_group','dummy','same_line'):
        monkeypatch.setattr(go2.imgui,name,lambda *args:None)
    assert go2._draw_teleop_pad(panel,280.)
    assert sent == [expected]
