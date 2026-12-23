from __future__ import annotations

from types import SimpleNamespace

import glfw
import pytest

from elesim_ui import control_panel
from elesim_ui.panels import control_4dof


@pytest.fixture
def keyboard(monkeypatch):
    panel = object.__new__(control_panel.ControlPanel)
    resets = []
    panel.service = SimpleNamespace(reset_simulation=lambda: resets.append("reset"),
                                    active_endpoint="sim-1",
                                    available_endpoints=[dict(endpoint_id="sim-1", role="sim")])
    panel._go2_was_active = True
    panel._go2_respawn_blocked = False
    panel._clear_respawn_shortcut()
    clock = [10.]
    callbacks, focus_callbacks, renderers, forwarded = {}, {}, {}, []
    monkeypatch.setattr(control_panel, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    monkeypatch.setattr(glfw, "get_window_attrib", lambda *_: glfw.TRUE)
    monkeypatch.setattr(glfw, "set_key_callback", lambda window, callback: callbacks.update({window: callback}))
    monkeypatch.setattr(glfw, "set_window_focus_callback", lambda window, callback: focus_callbacks.update({window: callback}))
    for name in ("char", "scroll", "cursor_pos", "window_size"):
        monkeypatch.setattr(glfw, f"set_{name}_callback", lambda *_: None)
    for window in ("main", "camera"):
        renderer = SimpleNamespace(io=SimpleNamespace(want_text_input=False),
                                   keyboard_callback=lambda *event: forwarded.append(event))
        renderers[window] = renderer
        panel._install_respawn_shortcut(window, renderer)

    def event(at, key=glfw.KEY_R, action=glfw.PRESS, mods=0, window="main"):
        clock[0] = at
        callbacks[window](window, key, 0, action, mods)

    return SimpleNamespace(panel=panel, resets=resets, event=event,
                           focus=focus_callbacks, renderers=renderers, forwarded=forwarded)


@pytest.mark.parametrize("window", ("main", "camera"))
def test_two_r_presses_respawn_once_and_block_held_motion(keyboard, window):
    keyboard.event(10., window=window)
    assert keyboard.resets == []
    keyboard.event(10.05, action=glfw.RELEASE, window=window)
    keyboard.event(10.4, window=window)
    assert keyboard.resets == ["reset"]
    assert keyboard.panel._go2_respawn_blocked is True
    assert keyboard.panel._go2_was_active is False
    keyboard.event(10.45, action=glfw.RELEASE, window=window)
    keyboard.event(10.49, window=window)
    assert keyboard.resets == ["reset"]


def test_keypad_tracks_num_lock_without_blocking_respawn(keyboard):
    keyboard.panel._glfw_window = "main"
    keyboard.event(9., key=glfw.KEY_KP_1, mods=glfw.MOD_NUM_LOCK)
    assert keyboard.panel._num_lock_on
    keyboard.event(9.1, key=glfw.KEY_NUM_LOCK, mods=glfw.MOD_NUM_LOCK)
    assert not keyboard.panel._num_lock_on
    keyboard.event(9.2, key=glfw.KEY_KP_1)
    assert not keyboard.panel._num_lock_on
    keyboard.event(10., mods=glfw.MOD_NUM_LOCK)
    keyboard.event(10.2, mods=glfw.MOD_NUM_LOCK)
    assert keyboard.resets == ["reset"]


def test_holding_r_does_not_turn_key_repeat_into_a_double_press(keyboard):
    keyboard.event(10.)
    keyboard.event(10.1, action=glfw.REPEAT)
    keyboard.event(10.2, action=glfw.REPEAT)
    assert keyboard.resets == []
    keyboard.event(10.3, action=glfw.RELEASE)
    keyboard.event(10.4)
    assert keyboard.resets == ["reset"]


def test_a_late_second_r_starts_a_new_pair(keyboard):
    keyboard.event(10.)
    keyboard.event(10.6)
    assert keyboard.resets == []
    keyboard.event(10.8)
    assert keyboard.resets == ["reset"]


def test_another_key_between_r_presses_cancels_the_pair(keyboard):
    keyboard.event(10.)
    keyboard.event(10.1, key=glfw.KEY_A)
    keyboard.event(10.2)
    assert keyboard.resets == []
    keyboard.event(10.3)
    assert keyboard.resets == ["reset"]


@pytest.mark.parametrize("mods", (glfw.MOD_CONTROL, glfw.MOD_ALT, glfw.MOD_SUPER, glfw.MOD_SHIFT))
def test_modified_r_does_not_respawn_or_complete_an_unmodified_pair(keyboard, mods):
    keyboard.event(10.)
    keyboard.event(10.1, mods=mods)
    keyboard.event(10.2, mods=mods)
    keyboard.event(10.3)
    assert keyboard.resets == []


def test_typing_r_in_an_input_cancels_the_pair(keyboard):
    keyboard.event(10.)
    keyboard.renderers["main"].io.want_text_input = True
    keyboard.event(10.1)
    keyboard.event(10.2)
    keyboard.renderers["main"].io.want_text_input = False
    keyboard.event(10.3)
    assert keyboard.resets == []


def test_leaving_the_window_cancels_the_pair(keyboard):
    keyboard.event(10.)
    keyboard.focus["main"]("main", glfw.FALSE)
    keyboard.focus["main"]("main", glfw.TRUE)
    keyboard.event(10.2)
    assert keyboard.resets == []


def test_unfocused_window_cannot_trigger_respawn(keyboard, monkeypatch):
    monkeypatch.setattr(glfw, "get_window_attrib", lambda *_: glfw.FALSE)
    keyboard.event(10.)
    keyboard.event(10.2)
    assert keyboard.resets == []


def test_r_presses_in_different_windows_do_not_form_a_pair(keyboard):
    keyboard.event(10., window="main")
    keyboard.event(10.1, window="camera")
    assert keyboard.resets == []


def test_shortcut_keeps_forwarding_keyboard_events_to_imgui(keyboard):
    keyboard.event(10.)
    keyboard.event(10.1, action=glfw.REPEAT)
    keyboard.event(10.2, action=glfw.RELEASE)
    assert keyboard.forwarded == [
        ("main", glfw.KEY_R, 0, glfw.PRESS, 0),
        ("main", glfw.KEY_R, 0, glfw.REPEAT, 0),
        ("main", glfw.KEY_R, 0, glfw.RELEASE, 0),
    ]


def test_respawn_button_uses_the_same_reset_and_motion_block(keyboard, monkeypatch):
    monkeypatch.setattr(control_4dof, "_control_label", lambda *_: None)
    monkeypatch.setattr(control_4dof, "scaled", lambda _panel, value: value)
    monkeypatch.setattr(control_4dof, "imgui", SimpleNamespace(button=lambda *_: True))
    control_4dof._draw_respawn_row(keyboard.panel)
    assert keyboard.resets == ["reset"]
    assert keyboard.panel._go2_respawn_blocked is True
    assert keyboard.panel._go2_was_active is False


@pytest.mark.parametrize("kind", ["key", "char", "scroll", "cursor_pos", "window_size"])
@pytest.mark.parametrize("failure", [False, True])
def test_input_callback_selects_owner_context_and_restores_previous(monkeypatch, kind, failure):
    panel = object.__new__(control_panel.ControlPanel)
    current, callbacks, observed = ["camera"], {}, []
    monkeypatch.setattr(control_panel.imgui, "get_current_context", lambda: current[0])
    panel._set_imgui_context = lambda context: current.__setitem__(0, context)
    panel._handle_respawn_key = lambda *args, **kwargs: None

    def receive(*args):
        observed.append(current[0])
        if failure:
            raise RuntimeError("input failed")

    renderer = SimpleNamespace(io=SimpleNamespace(want_text_input=False),
        keyboard_callback=receive, char_callback=receive, scroll_callback=receive,
        mouse_callback=receive, resize_callback=receive)
    for name in ("key", "char", "scroll", "cursor_pos", "window_size", "window_focus"):
        monkeypatch.setattr(glfw, f"set_{name}_callback",
            lambda window, callback, name=name: callbacks.__setitem__(name, callback))
    panel._install_respawn_shortcut("camera-window", renderer)
    current[0] = "main"
    args = ("camera-window", glfw.KEY_A, 0, glfw.PRESS, 0) if kind == "key" else ("camera-window", 1)
    if failure:
        with pytest.raises(RuntimeError, match="input failed"):
            callbacks[kind](*args)
    else:
        callbacks[kind](*args)
    assert observed == ["camera"]
    assert current[0] == "main"


def test_camera_source_selection_preserves_control_target(monkeypatch):
    panel = object.__new__(control_panel.ControlPanel)
    control_changes, camera_changes = [], []
    panel.service = SimpleNamespace(select_endpoint=control_changes.append)
    panel._refresh_endpoints = lambda: None
    panel._endpoint_cache = [{"endpoint_id": "sim-one", "role": "sim"}]
    panel._sim_view = SimpleNamespace(zed_preview=object(), zed_right_preview=None,
        state=SimpleNamespace(camera_source="zed"),
        session=SimpleNamespace(snapshot=SimpleNamespace(requested_sim_id="sim-one"), switch_target=camera_changes.append))
    monkeypatch.setattr(control_panel.imgui, "combo", lambda *args: (True, 1))
    panel._draw_camera_selector()
    assert camera_changes == ["sim-one"]
    assert control_changes == []
    assert panel._sim_view.state.camera_source == "sim"


def test_robot_respawn_only_requests_display_origin(keyboard):
    panel = keyboard.panel
    sent = []
    panel._sim_view = SimpleNamespace(session=SimpleNamespace(
        send_command=lambda *args: sent.append(args)))
    panel.service.available_endpoints = [
        dict(endpoint_id="robot-go2", role="robot", instance_id="boot-a"),
        dict(endpoint_id="other-robot", role="robot", instance_id="boot-b"),
        dict(endpoint_id="other-sim", role="sim")]
    for active in ("", "unknown", "other-robot", "other-sim"):
        panel.service.active_endpoint = active
        panel.respawn_simulation()
    panel.service.active_endpoint = "robot-go2"
    keyboard.event(10.)
    keyboard.event(10.2)
    panel.respawn_simulation()
    panel._sim_view = None
    panel.respawn_simulation()
    assert sent == [("reset_mirror_origin", {
        "robot_id": "robot-go2", "robot_boot_id": "boot-a", "ttl_s": 2.0})] * 2
    assert not keyboard.resets and panel._go2_was_active and not panel._go2_respawn_blocked


@pytest.mark.parametrize('state,label', [('CLEAR', 'Passed'), ('OVERLAP', 'Blocked'),
                                         ('MARGIN', 'Blocked'), ('UNRESOLVED', 'Blocked')])
def test_manual_clearance_diagnostic(monkeypatch, state, label):
    lines = []
    monkeypatch.setattr(control_4dof.imgui, 'text_colored', lambda text, *args: lines.append(text))
    monkeypatch.setattr(control_4dof.imgui, 'text_wrapped', lines.append)
    report = dict(state=state, elapsed_ms=1.24)
    if state == 'UNRESOLVED':
        report.update(reason='timeout')
    else:
        report.update(pair='claw / floor', gap_mm=5, margin_mm=15)
    session = SimpleNamespace(service_value=lambda *args: dict(manual_clearance=report))
    panel = SimpleNamespace(service=SimpleNamespace(session=session))
    control_4dof._draw_manual_clearance(panel)
    assert label in lines[0] and state in lines[0]
    assert ('timeout' if state == 'UNRESOLVED' else 'claw / floor') in lines[1]


def test_manual_obstacle_scope_visible_before_first_robot_motion(monkeypatch):
    lines = []
    monkeypatch.setattr(control_4dof.imgui, 'text_wrapped', lines.append)
    session = SimpleNamespace(service_value=lambda *args: {'robot_hug_target': True})
    control_4dof._draw_manual_clearance(SimpleNamespace(service=SimpleNamespace(session=session)))
    assert 'world.yaml' in lines[0] and 'excluded' in lines[0]


@pytest.mark.parametrize('report,expected', [
    (dict(state='CLEAR', clipped=True, limit=dict(pair='claw / plate', gap_mm=1., margin_mm=2.)),
     ['Limited', 'claw / plate', 'Path check only', 'Status > Hardware']),
    (dict(state='CLEAR', cause='DISPATCH', reason='DDS write failed'),
     ['Dispatch failed', 'DDS write failed', 'Motion may continue', 'Status > Hardware']),
    (dict(state='UNRESOLVED', cause='TIMEOUT'), ['No new goal sent', 'Pilot load']),
    (dict(state='UNRESOLVED', cause='INPUT'), ['No new goal sent', 'feedback', 'Status > Hardware']),
    (dict(state='UNRESOLVED', cause='CHECKER'), ['No new goal sent', 'native checker']),
    (dict(state='MARGIN'), ['No new goal sent', 'previous move may continue', 'different path']),
])
def test_manual_result_does_not_imply_motion_stopped(monkeypatch, report, expected):
    lines = []
    monkeypatch.setattr(control_4dof.imgui, 'text_colored', lambda text, *args: lines.append(text))
    monkeypatch.setattr(control_4dof.imgui, 'text_wrapped', lines.append)
    live = SimpleNamespace(pilot_online=True, last_snapshot_age_s=.05)
    session = SimpleNamespace(status=live, service_value=lambda *args: dict(
        manual_clearance=dict(report, elapsed_ms=1., action='slider')))
    panel = SimpleNamespace(service=SimpleNamespace(session=session))
    control_4dof._draw_manual_clearance(panel)
    assert all(part in ' '.join(lines) for part in expected)
    if report['state'] == 'CLEAR':
        assert 'No new goal sent' not in ' '.join(lines)
    lines.clear()
    live.last_snapshot_age_s = .36
    control_4dof._draw_manual_clearance(panel)
    assert len(lines) == 1 and 'fresh Pilot snapshot' in lines[0]
