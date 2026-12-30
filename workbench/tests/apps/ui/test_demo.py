from types import SimpleNamespace

import pytest

from elesim_protocol import SimMappingConfig, ControlU, decode_value, encode_value
from elesim_ui.exhibition import DemoPanel, DemoSession, video_label
from elesim_ui.sim_session import UiSimSession


def ui():
    session = DemoSession(ui_id="ui", pilot_id="pilot", autostart=False, pilot_stale_s=.5)
    session._observe_pilot(True, "first")
    session._last_snapshot_at = session.clock()
    session._service = dict(demo_ticket="f"*32)
    return session


def test_operator_commands_do_not_survive_disconnect_or_stop():
    session = ui()
    session.command("slider", axis="s1", value=120.)
    with pytest.raises(RuntimeError):
        session.command("open")
    session.command("stop")
    assert [v.kwargs for v in session._requests.values()] == [{"action": "stop"}]
    session._observe_pilot(False, "")
    assert session.view()[1] == {}
    assert not session._outbox
    session._observe_pilot(True, "new")
    with pytest.raises(RuntimeError):
        session.command("home")


def test_safety_stop_preempts_live_controls_and_discards_draft():
    session = ui()
    fault = "motor current limit exceeded: ID 2 measured 2859 mA (limit 2500 mA)"
    session._service.update(current_host_state=SimpleNamespace(torque_enabled=True, safety_fault=fault),
                            arm_trajectory=dict(phase="idle", demo_generation="a"*32, sport_available=True))
    panel = DemoPanel(session, None)
    panel.drafts["linear"] = 12.
    panel._sync_scene()
    assert panel.fault == fault and not panel.live and not panel.ready
    assert not panel.manual and not panel.moving and not panel._go2_sport_enabled
    assert not panel.drafts
    session._observe_pilot(False, "")
    panel._sync_scene()
    assert not panel.fault and not panel.live


def test_drag_cannot_finish_on_another_authority():
    session = ui()
    session._service["arm_trajectory"] = dict(demo_generation="b"*32)
    with pytest.raises(RuntimeError, match="Control changed"):
        session.command("slider", axis="linear", value=234., displayed_generation="a"*32)
    assert not session._outbox
    session.command("stop", displayed_generation="a"*32)
    assert len(session._outbox) == 1


def test_release_cannot_drop_emergency_stop_or_replay_velocity():
    session = ui()
    session.command("sport_move", velocity=[.8, .0, .0])
    session.command("estop")
    session.command("sport_stop")
    assert [session._requests[k].kwargs["action"] for k in session._outbox] == ["estop", "sport_stop"]


def test_sport_keyboard_requires_release_after_ctrl_or_focus_change(monkeypatch):
    from elesim_ui.panels import go2
    from elesim_protocol import CAPABILITY_GO2_SIT
    session = ui()
    session._service.update(
        current_host_state=SimpleNamespace(torque_enabled=False),
        available_endpoints=[dict(endpoint_id="robot", capabilities=[CAPABILITY_GO2_SIT])],
        active_endpoint="robot", arm_trajectory=dict(phase="idle", demo_generation="a"*32,
                                                     sport_available=True))
    panel = DemoPanel(session, None, trial=True)
    panel._sync_scene()
    keys, calls = set(), []
    monkeypatch.setattr(go2, "_key_down", lambda panel, key: key in keys)
    panel.submit = lambda action, **fields: calls.append((action, fields))
    def press(*pressed):
        keys.clear()
        keys.update(pressed)
        panel._go2_last_command_at = 0.
        go2.update_go2_input(panel)
    k = go2.glfw
    press(k.KEY_W)
    press()
    press(k.KEY_LEFT_CONTROL, k.KEY_W)
    press(k.KEY_W)
    press()
    assert not calls
    for key, direction in ((k.KEY_W, [.8, 0., 0.]), (k.KEY_S, [-.8, 0., 0.]),
                           (k.KEY_A, [0., .35, 0.]), (k.KEY_D, [0., -.35, 0.]),
                           (k.KEY_Q, [0., 0., .8]), (k.KEY_E, [0., 0., -.8])):
        press(key)
        assert calls[-1] == ("sport_move", {"velocity": direction})
        press()
        assert calls[-1] == ("sport_stop", {})
    for key in (k.KEY_C, k.KEY_C, k.KEY_Z, k.KEY_Z):
        press(key)
        press(key)
        press()
    assert [fields["pose"] for name, fields in calls if name == "sport_pose"] == [
        "stand_down", "stand_up", "sit_down", "stand_up"]
    press(k.KEY_A)
    press(k.KEY_SPACE, k.KEY_A)
    press(k.KEY_A)
    assert calls[-1] == ("sport_stop", {})
    press()
    press(k.KEY_Q)
    panel._go2_sport_enabled = False
    press(k.KEY_Q)
    panel._go2_sport_enabled = True
    press(k.KEY_Q)
    assert calls[-1] == ("sport_stop", {})
    panel.sim_only = True
    panel._sync_scene()
    assert not panel._go2_sport_enabled
    press()
    press(k.KEY_W)
    assert calls[-1] == ("sport_stop", {})


def test_sport_pad_excludes_only_ctrl(monkeypatch):
    from elesim_ui.panels import go2
    names = []
    def button(_panel, kind, *args, **kwargs):
        names.append(kind)
        return False, False
    monkeypatch.setattr(go2, "_shape_button", button)
    monkeypatch.setattr(go2, "_style_spacing_x", lambda: 8.)
    monkeypatch.setattr(go2, "scaled", lambda p, size: size)
    monkeypatch.setattr(go2, "_center_next_item", lambda *args: None)
    for fn in ("dummy", "begin_group", "end_group", "same_line"):
        monkeypatch.setattr(go2.imgui, fn, lambda *args: None)
    go2._draw_pad_buttons(SimpleNamespace(_go2_sport_only=True), 400., set(), False, True, "")
    assert names == ["up", "turn_left", "left", "stop", "right", "turn_right", "down", "toggle_pose", "sit"]


def test_lost_read_cannot_block_a_newer_view_or_overwrite_it():
    from elesim_protocol.payloads import OperatorViewSnapshot
    session = ui()
    now = session.clock()
    session.clock = lambda: now
    session.view()
    for _ in range(5):
        session._schedule_snapshot(now=now)
        now += .101
    assert len(session._requests) == 4
    ids = list(session._requests)
    assert session._requests[ids[0]].kwargs["displayed_ticket"] == "f"*32
    for key, char in ((ids[-1],"d"),(ids[-2],"a")):
        session._complete(key, ok=True, now=now,
                          result=OperatorViewSnapshot({}, {"demo_ticket":char*32}).to_payload())
    assert session.view()[1]["demo_ticket"] == "d"*32
    assert not session._requests and not session._outbox


def test_decoded_video_does_not_imply_live_mirror():
    sim = UiSimSession(ui_id="ui", sim_id="sim", autostart=False)
    sim._active_sim_id = "sim"
    sim._handle_status(SimpleNamespace(source_id="sim", payload={
        "schema_version": 1, "epoch": 1, "paused": False, "speed": 1.,
        "debug_visible": False, "sim_time_s": 4., "demo_mirror": "measured"}))
    assert sim.demo_mirror == "measured"
    assert "waiting" in video_label(sim)[0]
    sim._status_at -= 2.
    assert not sim.demo_mirror
    assert "FROZEN" in video_label(SimpleNamespace(connected_streams=("observer",),
                                                 demo_mirror="held"))[0]


def test_headless_imgui_draws_operator_states(monkeypatch):
    imgui = pytest.importorskip("imgui")
    labels = []
    plain, warnings = [], []
    draw_plain, draw_warning = imgui.text, imgui.text_wrapped
    monkeypatch.setattr(imgui, "text", lambda msg: plain.append(msg) or draw_plain(msg))
    monkeypatch.setattr(imgui, "text_wrapped", lambda msg: warnings.append(msg) or draw_warning(msg))
    draw_text = imgui.text_colored

    def record_label(text, *args, **kwargs):
        if text.startswith("Arm limit"):
            labels.append(text)
        return draw_text(text, *args, **kwargs)

    monkeypatch.setattr(imgui, "text_colored", record_label)
    context = imgui.create_context()
    try:
        io = imgui.get_io()
        io.ini_file_name = None
        io.fonts.get_tex_data_as_rgba32()
        session = ui()
        camera = SimpleNamespace(state=SimpleNamespace(camera_source="sim"), draw=lambda: None,
                                 zed_preview=None, zed_right_preview=None,
                                 session=SimpleNamespace(connected_streams=(), demo_mirror=""))
        panel = DemoPanel(session, camera)
        assert tuple(panel._workspace_tabs) == ("Manual", "Status")
        assert not hasattr(panel, "servoing")
        for size in ((1280, 800), (680, 500)):
            io.display_size = size
            for phase in ("idle", "ready", "executing", "failed", "safety-stop", "hold", "offline"):
                limits = {str(i): 4400 for i in range(1, 5)}
                if phase == "ready":
                    limits.update({"1": 2500, "3": 2500, "4": 2500})
                session._service = {} if phase == "offline" else dict(
                    active_endpoint="robot", demo_ticket="f"*32,
                    current_host_state=SimpleNamespace(claw_closed=False, torque_enabled=True),
                    control_mapping=decode_value(encode_value(SimMappingConfig())),
                    current_control_u=ControlU(240., 180., 10., 10.),
                    arm_trajectory=dict(phase=phase, plan_id="b"*32, waypoint=23, waypoints=2001,
                                        arm_command=dict(fresh=phase != "failed", limits=limits,
                                                         measured=[0.]*4, claw_load_permille={
                                                             "idle": 0, "ready": 250}.get(phase)),
                                        demo_generation="a"*32))
                if phase in ("safety-stop", "hold"):
                    session._service["current_host_state"].safety_fault = (
                        "motor current limit exceeded: ID 2 measured 2859 mA (limit 2500 mA)")
                    if phase == "hold":
                        session._service["current_host_state"].safety_fault = "communication hold: ID 2"
                    session._service["demo_ticket"] = ""
                    del session._service["arm_trajectory"]["demo_generation"]
                for tab in panel._workspace_tabs:
                    before = len(labels)
                    warnings.clear()
                    panel._workspace_tab_request = tab
                    imgui.new_frame()
                    panel._draw_controls_window()
                    imgui.render()
                    assert imgui.get_draw_data().total_vtx_count
                    if phase == "hold":
                        assert any("Communication hold" in msg for msg in warnings)
                        assert not any("OFF requested" in msg for msg in warnings)
                    if phase in ("safety-stop", "hold", "offline", "failed"):
                        assert len(labels) == before
        assert {s for s in plain if s.startswith("Gripper load")} == {
            "Gripper load   0.0%", "Gripper load   25.0%", "Gripper load   --"}
        assert set(labels) == {"Arm limit  4400 mA", "Arm limit  2500/4400/2500/2500 mA"}
    finally:
        imgui.destroy_context(context)
