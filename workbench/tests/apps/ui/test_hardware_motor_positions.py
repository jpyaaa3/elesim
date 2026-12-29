from types import SimpleNamespace as NS

from elesim_ui.panels import hardware


def test_current_color_uses_common_arm_limit_without_robot_telemetry():
    from elesim_ui.panels import live_visual_status as view

    assert view._current_color(NS(), -4400) is None
    assert view._current_color(NS(), 4401) == view._CURRENT_RED_COLOR
    assert view._current_color(NS(_current_limit_ma=2100), -2101) == view._CURRENT_RED_COLOR


def test_hardware_panel_shows_robot_motor_feedback_keyed_by_dynamixel_id(monkeypatch):
    rendered = []
    monkeypatch.setattr(
        hardware,
        "imgui",
        NS(
            separator=lambda: None,
            text=lambda value: rendered.append(str(value)),
            same_line=lambda *_args: None,
        ),
    )

    hardware._draw_motor_position_rows(
        NS(),
        NS(
            motor_positions_raw={"1": 2048, "2": 6126},
            motor_positions_deg={1: 180.0, 2: 179.8},
        ),
    )

    assert any("linear" in line and "2048" in line and "180.0" in line for line in rendered)
    assert any("roll" in line and "6126" in line and "179.8" in line for line in rendered)


def test_hardware_panel_keeps_accepting_named_motor_feedback(monkeypatch):
    rendered = []
    monkeypatch.setattr(
        hardware,
        "imgui",
        NS(
            separator=lambda: None,
            text=lambda value: rendered.append(str(value)),
            same_line=lambda *_args: None,
        ),
    )

    hardware._draw_motor_position_rows(
        NS(),
        NS(motor_positions_raw={"linear": 3210}, motor_positions_deg={"linear": 281.3}),
    )

    assert any("linear" in line and "3210" in line and "281.3" in line for line in rendered)


def test_hardware_current_table_uses_motor_ids_and_keeps_gripper_load_separate(monkeypatch):
    from elesim_ui.panels import live_visual_status as view
    tables, lines = {}, []
    monkeypatch.setattr(view, "_draw_columns_table", lambda panel, key, labels, values, **kwargs: tables.__setitem__(key, values))
    monkeypatch.setattr(view, "_draw_go2_torque_table", lambda *args: None)
    monkeypatch.setattr(view, "_current_color", lambda *args: None)
    monkeypatch.setattr(view, "_line", lambda *args, **kwargs: lines.append(args))
    host = NS(connected=True, rx_age_s=0., motor_currents_ma={"linear": 0, "1": -97, 2: 0, "3": 123, "4": -42},
        claw_load_permille=230)
    panel = NS(_host_state=host, state=NS(perception_running=False))
    view._draw_hardware_brief(panel)
    values = tables["hardware_current_table"]
    assert values == ("-97mA", "0mA", "123mA", "-42mA", "23%")
    lines.clear()
    host.motor_currents_ma["5"] = 17
    view._draw_hardware_brief(panel)
    assert tables["hardware_current_table"][4] == "23%"
    for invalid in (None, -1, 1001, True):
        host.claw_load_permille = invalid
        view._draw_hardware_brief(panel)
        assert tables["hardware_current_table"][4] == "-"
    host.connected = False
    view._draw_hardware_brief(panel)
    assert tables["hardware_current_table"] == ("-",) * 5


def test_diagnostic_units_and_missing_feedback(monkeypatch):
    from elesim_ui.panels import live_visual_status as view
    tables = {}
    monkeypatch.setattr(view, "_draw_columns_table", lambda panel, key, labels, values, **kwargs: tables.update({key: values}))
    monkeypatch.setattr(view, "_line", lambda *args: None)
    monkeypatch.setattr(view, "imgui", NS(text_wrapped=lambda text: None))
    arm = dict(fresh=True, measured=[0.]*4, sent=dict(q=[.001, 0., 0., 0.]))
    view._draw_arm_command(None, arm)
    assert tables["arm_Sent - measured"] == ("1.00","0.00","0.00","0.00")
    view._draw_arm_command(None, dict(fresh=False))
    assert tables["arm_Measured"] == ("-",)*4


def test_hardware_status_stops_showing_cached_feedback_after_disconnect(monkeypatch):
    from elesim_ui.panels import live_visual_status as view
    tables, lines = {}, []
    monkeypatch.setattr(view, "_draw_columns_table", lambda panel, key, labels, values, **kw:
                        tables.update({key: (values, kw.get("colors"))}))
    monkeypatch.setattr(view, "_draw_go2_torque_table", lambda *args: None)
    monkeypatch.setattr(view, "_line", lambda *args, **kwargs: lines.append(args))
    host = NS(connected=True, rx_age_s=0., motor_currents_ma={"1": 222}, claw_load_permille=222)
    status = NS(dds_online=True, pilot_discovered=True, pilot_online=True, last_snapshot_age_s=.05)
    arm = dict(target="robot", discovered=True, lease_reply=True, fresh=True, torque=False, owner="pilot-a",
               measured=[0]*4, currents={"1":0,"2":3000,"3":3000,"5":712}, claw_load_permille=375,
               limits={"1":2500,"2":4400,"3":2500,"4":2500})
    session = NS(status=status, service_value=lambda *args: {"arm_command": arm})
    panel = NS(_host_state=host, service=NS(session=session), state=NS(perception_running=False))
    view._draw_hardware_brief(panel)
    values, colors = tables["hardware_current_table"]
    assert values == ("0mA","3000mA","3000mA","-", "37.5%")
    assert colors[1] is None and colors[2] == view._CURRENT_RED_COLOR
    assert ("Lease owner","pilot-a") in lines and ("Torque","off") in lines
    assert ("Robot lease reply", "received") in lines
    assert ("Pilot discovery", "found") in lines and ("Arm feedback", "fresh") in lines
    del arm["claw_load_permille"]
    view._draw_hardware_brief(panel)
    assert tables["hardware_current_table"][0][4] == "22.2%"
    arm["claw_load_permille"] = None
    view._draw_hardware_brief(panel)
    assert tables["hardware_current_table"][0][4] == "-"
    arm["fresh"] = False
    view._draw_hardware_brief(panel)
    assert tables["hardware_current_table"][0] == ("-",)*5
    arm["fresh"] = True
    for online, age in [(False, .05), (True, .36)]:
        status.dds_online = status.pilot_online = online
        status.last_snapshot_age_s = age
        lines.clear()
        view._draw_hardware_brief(panel)
        assert ("Lease owner","unknown") in lines
        assert tables["hardware_current_table"][0] == ("-",)*5
        assert tables["hardware_host_table"][0][0] == "Offline"
        assert not any(label == "Gripper estimated load" for label, *_ in lines)
