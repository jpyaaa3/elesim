from types import SimpleNamespace as NS

import pytest

from elesim_ui.panels import ik


@pytest.mark.parametrize("phase,clicked,expected", [
    ("idle", "Plan", "plan_arm_to_target"),
    ("ready", "Execute", "execute_arm_trajectory"),
    ("planning", "Execute", None),
    ("executing", "Plan", None),
    ("settling", "Plan", None),
    ("idle", "Stop", None),
    ("planning", "Stop", "cancel_arm_trajectory"),
    ("ready", "Stop", "cancel_arm_trajectory"),
    ("settling", "Stop", "cancel_arm_trajectory"),
    ("executing", "Stop", "cancel_arm_trajectory"),
])
def test_plan_execute_cancel_are_separate_and_gated(monkeypatch, phase, clicked, expected):
    calls = []
    capture_status(monkeypatch)
    ik.imgui.tree_node = lambda _: False
    ik.imgui.button = lambda name, width: name == clicked
    status = dict(available=True, phase=phase, plan_id="prepared-id", duration_s=1.,
                  current_xyz=[.3, 0., .2], target_xyz=[.3, 0., .21])
    service = NS(session=NS(service_value=lambda *args: status))
    for name in ("plan_arm_to_target", "execute_arm_trajectory", "cancel_arm_trajectory"):
        setattr(service, name, lambda *args, method=name, **kwargs: calls.append((method, args)))
    panel = NS(service=service)
    ik._draw_curobo(panel)
    assert [name for name, args in calls] == ([] if expected is None else [expected])
    if expected == "execute_arm_trajectory":
        assert calls[0][1] == ("prepared-id",)


def capture_status(monkeypatch):
    messages = []
    no_op = lambda *args, **kwargs: None
    monkeypatch.setattr(ik, "imgui", NS(
        STYLE_ALPHA=1,
        get_style=lambda: NS(alpha=1.),
        align_text_to_frame_padding=no_op,
        push_item_width=no_op,
        pop_item_width=no_op,
        SLIDER_FLAGS_NO_INPUT=128,
        slider_int=lambda key, value, *args, **kwargs: (False, value),
        push_style_var=no_op,
        pop_style_var=no_op,
        text=lambda value: messages.append(str(value)),
        text_disabled=lambda value: messages.append(str(value)),
        text_wrapped=lambda value: messages.append(str(value)),
        same_line=no_op,
        button=lambda _label, width: False,
        selectable=lambda label: (False, False),
        tree_node=lambda _: True,
        tree_pop=no_op,
        get_content_region_available_width=lambda: 320,
    ))
    return messages


@pytest.mark.parametrize("robot,hold,summary", [
    (False, dict(success=True, hold_s=5.29), "Sim hold passed (5.29 s)"),
    (False, dict(success=False, hold_s=2.), "Sim hold failed (2.00 s)"),
    (False, None, "Grasp unverified"),
    (True, dict(success=True, hold_s=5.29), "Grasp unverified"),
])
def test_hug_completion_distinguishes_playback_and_sim_contact(monkeypatch, robot, hold, summary):
    messages = capture_status(monkeypatch)
    status = dict(hug_diameter_mm=100, robot_hug_target=robot, sim_hold=hold)
    ik._draw_trajectory_report(NS(), status, "completed", False)
    assert f"Hug 100 mm | completed | {summary}" in messages


def test_request_error_is_kept_after_callback_and_other_snapshots(monkeypatch):
    messages = capture_status(monkeypatch)
    callbacks = {}
    def request(**kwargs): callbacks.update(kwargs)
    status = dict(available=True, phase="idle")
    panel = NS(service=NS(plan_arm_to_target=request, session=NS(service_value=lambda *_: status)))
    ik._path_request(panel, "plan_arm_to_target")
    assert panel._curobo_action["pending"]
    callbacks["on_error"]("Robot not connected")
    assert not panel._curobo_action["pending"]
    assert panel._curobo_action["error"] == "Robot not connected"
    for phase in ("idle", "ready"):
        status["phase"] = phase
        messages.clear()
        ik._draw_curobo(panel)
        assert "Request failed: Robot not connected" in messages, (phase, messages)
        assert any("Status > Hardware" in line for line in messages)
        assert any("[ID unavailable]" in line for line in messages)


def test_stop_failure_keeps_own_request_across_disconnect(monkeypatch):
    messages = capture_status(monkeypatch)
    callbacks = []
    def submit(**kwargs):
        callbacks.append(kwargs)
        return f"req-{len(callbacks)}"
    live = NS(pilot_online=True, last_snapshot_age_s=0., last_failure="other request")
    session = NS(status=live, service_value=lambda *_: {"phase": "executing"})
    panel = NS(service=NS(session=session, plan_arm_to_target=submit, cancel_arm_trajectory=submit))
    ik._path_request(panel, "plan_arm_to_target")
    ik._path_request(panel, "cancel_arm_trajectory")
    callbacks[1]["on_error"]("timeout")
    callbacks[0]["on_error"]("late failure")
    stamp = panel._curobo_action["failed_at"]
    for live.pilot_online in (False, True):
        messages.clear()
        ik._draw_curobo(panel)
        assert f"{stamp} cancel_arm_trajectory [req-2]" in messages
        assert "Request failed: timeout" in messages
        assert any("Stop unconfirmed" in line and "Status > Hardware" in line for line in messages)


@pytest.mark.parametrize("current_xyz", [
    None,
    [],
    [0.1, 0.2],
    [0.1, 0.2, float("nan")],
    "0.1,0.2,0.3",
])
def test_use_current_xyz_ignores_missing_or_invalid_pose(monkeypatch, current_xyz):
    disabled_messages = capture_status(monkeypatch)
    targets = []
    ik.imgui.selectable = lambda label: (True, True)
    status = {"available": True, "phase": "idle", "current_xyz": current_xyz}
    panel = NS(
        service=NS(session=NS(service_value=lambda *_args: status)),
        state=NS(set_target=lambda *xyz: targets.append(xyz)),
    )

    ik._draw_curobo(panel)

    assert targets == []
    assert any("measured pose unavailable" in message for message in disabled_messages)


def test_use_current_xyz_copies_a_valid_measured_pose(monkeypatch):
    targets = []
    capture_status(monkeypatch)
    ik.imgui.selectable = lambda label: (label == "Use current XYZ", True)
    sent = []
    status = {"available": True, "phase": "idle", "current_xyz": [0.1, -0.2, 0.3]}
    panel = NS(
        service=NS(send_current_target_meta=lambda source: sent.append(source), session=NS(service_value=lambda *_args: status)),
        state=NS(set_target=lambda *xyz: targets.append(xyz)),
    )

    ik._draw_curobo(panel)

    assert sent == ["target"]
    assert targets == [(0.1, -0.2, 0.3)]


def test_settling_status_displays_axis_residual_from_final_goal(monkeypatch):
    messages = capture_status(monkeypatch)
    status = {
        "available": True,
        "phase": "settling",
        "tracking": {"error": [0.001, 0.01, 0., 0.],
                     "goal_error": [0.004, 0.08, 0.01, 0.]},
    }
    panel = NS(service=NS(session=NS(service_value=lambda *_args: status)))

    ik._draw_curobo(panel)

    assert any("Goal residual: Linear 4.00 mm" in value for value in messages)
    assert any("limit 8 mm / 0.12 rad" in value for value in messages)


def test_target_status_shows_object_and_planned_claw_centers(monkeypatch):
    messages = capture_status(monkeypatch)
    status = {
        "available": True,
        "phase": "ready",
        "target_xyz": [.12, -.01, .5],
        "direction_error_deg": 13.45,
        "planned_xyz": [.121, -.012, .499],
    }
    panel = NS(service=NS(session=NS(service_value=lambda *_args: status)))

    ik._draw_curobo(panel)

    assert any("Planned direction error: 13.4 deg" in value for value in messages)
    assert any("between the open claws" in value for value in messages)
    assert any("Object center XYZ: 0.1200, -0.0100, 0.5000 m" in value for value in messages)
    assert any("Planned claw-center XYZ: 0.1210, -0.0120, 0.4990 m" in value
               for value in messages)


@pytest.mark.parametrize("clicked,method,arguments", [
    ("Save completed path", "save_arm_trajectory", ("demo", "completed-id")),
    ("Load and validate", "load_arm_trajectory", ("saved-id",)),
    ("Execute", "execute_arm_trajectory", ("return-id",)),
])
def test_saved_path_requests_are_separate(monkeypatch, clicked, method, arguments):
    messages = capture_status(monkeypatch)
    calls = []
    ik.imgui.button = lambda text, width: text == clicked
    ik.imgui.selectable = lambda text: (text == clicked, True)
    ik.imgui.combo = lambda *args: (False, 0)
    ik.imgui.input_text = lambda *args: (True, "demo")
    returning = clicked == "Execute"
    status = dict(phase="ready" if returning else "completed", available=True,
                  returning_to_start=returning, plan_id="return-id" if returning else "",
                  completion_id="" if returning else "completed-id",
                  saved_paths=[dict(name="demo", id="saved-id")])
    panel = NS(service=NS(session=NS(service_value=lambda *_: status)))
    monkeypatch.setattr(ik, "_path_request", lambda panel, name, *args: calls.append((name, args)))
    ik._draw_curobo(panel)
    assert calls == [(method, arguments)]
    if returning:
        assert any("Return to start" in message for message in messages)


@pytest.mark.parametrize("status", [{}, {"available": True, "phase": "idle", "blocked_reason": "lease required",
                                        "can_plan": False}])
def test_manual_panel_targets_and_hug_with_details_collapsed(monkeypatch, status):
    messages = capture_status(monkeypatch)
    buttons, inputs = [], []
    monkeypatch.setattr(ik, "panel_header", lambda *args, **kwargs: (True, True))
    monkeypatch.setattr(ik, "_draw_float3_input",
                        lambda panel, label, values, *args, **kwargs: (inputs.append(label), values))
    ik.imgui.tree_node = lambda _: False
    ik.imgui.button = lambda label, width: buttons.append(label) or True
    panel = NS(_ik_header_init_open=True, state=NS(target_x=1, target_y=2, target_z=3, target_vx=1, target_vy=0, target_vz=0),
               service=NS(session=NS(service_value=lambda *_: status)))
    ik.draw_ik_panel(panel)
    assert inputs == ["Target xyz", "Target dir"]
    assert buttons == ["Plan", "Execute", "Stop", "Hug"]
    assert not hasattr(panel, "_curobo_action")
    assert messages[:2] == ["Target diameter", "Arm trajectory | idle | " + ("Blocked" if status else "Unavailable")]
    if status:
        assert "Planning unavailable: lease required" in messages


def test_stop_can_interrupt_pending_plan_once(monkeypatch):
    capture_status(monkeypatch)
    requests = []
    panel = NS(service=NS(session=NS(service_value=lambda *_: {"phase": "idle"}),
                          plan_arm_to_target=lambda **kw: requests.append(kw),
                          cancel_arm_trajectory=lambda **kw: requests.append(kw)))
    ik._path_request(panel, "plan_arm_to_target")
    ik.imgui.button = lambda label, width: label == "Stop"
    ik._draw_curobo(panel)
    requests[0]["on_result"]({})
    ik._draw_curobo(panel)
    assert len(requests) == 2
    assert panel._curobo_action["name"] == "cancel_arm_trajectory"
    assert panel._curobo_action["pending"]


@pytest.mark.parametrize("accepted", [True, False])
def test_stop_callback_eviction_allows_explicit_retry_without_replay(monkeypatch, accepted):
    from elesim_ui.operator import RemoteControlService
    from elesim_ui.operator_session import OperatorSession

    messages = capture_status(monkeypatch)
    session = OperatorSession(ui_id="ui", pilot_id="pilot", max_pending=16, autostart=False)
    panel = NS(service=RemoteControlService(session, NS()))
    ik._path_request(panel, "cancel_arm_trajectory")
    action = panel._curobo_action
    request_id = action["request_id"]
    assert session._requests[request_id].kwargs == {}
    session._complete(request_id, ok=accepted, error="test failure", now=session.clock())
    for i in range(session.max_pending):
        session._enqueue_callback(lambda _: None, i)
    assert len(session._callbacks) == session.max_pending
    assert action["pending"]
    panel.service.poll()
    ik._draw_curobo(panel)
    assert not action["pending"] and session.pending_count == 0
    assert any(request_id in line for line in messages)
    assert any("Outcome unconfirmed: UI callback queue full" in line for line in messages)
    assert any("Stop unconfirmed" in line for line in messages)
    ik.imgui.button = lambda label, width: label == "Stop"
    ik._draw_curobo(panel)
    ik._draw_curobo(panel)
    assert panel._curobo_action["request_id"] != request_id
    assert session.pending_count == 1


def test_target_direction_edit_updates_marker_without_planning(monkeypatch):
    capture_status(monkeypatch)
    calls = []
    monkeypatch.setattr(ik, "panel_header", lambda *args, **kwargs: (True, True))
    monkeypatch.setattr(ik, "_draw_float3_input",
                        lambda panel, label, values, key, **kwargs:
                        (True, (0., 0., -1.)) if key == "ik_target_dir" else (False, values))
    state = NS(target_x=1., target_y=2., target_z=3., target_vx=1., target_vy=0., target_vz=0.,
               set_target_dir=lambda *args: calls.append(args))
    service = NS(session=NS(service_value=lambda *_: {"available": True, "phase": "idle"}),
                 send_current_target_meta=lambda source: calls.append(source))
    panel = NS(_ik_header_init_open=True, state=state, service=service)
    ik.draw_ik_panel(panel)
    assert calls == [(0., 0., -1.), "target"]
    assert not hasattr(panel, "_curobo_action")


@pytest.mark.parametrize("index,diameter", [(0, 50), (10, 100), (11, 105), (30, 200)])
def test_hug_slider_selects_policy_only_on_click(monkeypatch, index, diameter):
    capture_status(monkeypatch)
    calls = []
    panel = NS(state=NS(target_x=.4, target_y=.1, target_z=.5),
               service=NS(session=NS(service_value=lambda *_: {"can_hug": True}),
                          start_manual_hug=lambda xyz, mm, **kw: calls.append((xyz, mm))))
    def slide(label, value, low, high, **kw):
        assert (low, high) == (0, 30)
        return True, index
    ik.imgui.slider_int = slide
    ik._draw_curobo(panel)
    assert not calls and panel._hug_diameter_mm == diameter
    ik.imgui.button = lambda label, width: label == "Hug"
    ik._draw_curobo(panel)
    ik._draw_curobo(panel)
    assert calls == [([.4, .1, .5], diameter)]


def test_robot_hug_plans_without_executing_and_binds_diameter(monkeypatch):
    capture_status(monkeypatch)
    calls = []
    status = dict(can_hug=True, robot_hug_target=True, phase="idle")
    panel = NS(state=NS(target_x=.4703, target_y=.1391, target_z=.55), _hug_diameter_mm=180,
               service=NS(session=NS(service_value=lambda *_: status),
                          start_manual_hug=lambda *a, **kw: calls.append(a),
                          execute_arm_trajectory=lambda *a, **kw: calls.append(a)))
    ik.imgui.button = lambda label, width: label == "Plan Hug"
    ik._draw_curobo(panel)
    assert calls == [([.4703, .1391, .55], 180, True)]
    panel._curobo_action = {}
    status.update(phase="ready", robot_hug_plan=True, plan_id="one", preview={"plan_id": "one"},
                  hug_diameter_mm=180)
    ik.imgui.button = lambda label, width: label == "Execute Hug"
    panel._hug_diameter_mm = 185
    ik._draw_curobo(panel)
    assert len(calls) == 1
    panel._hug_diameter_mm = 180
    ik._draw_curobo(panel)
    assert calls[1] == ("one", 180)


@pytest.mark.parametrize("robot", [True, False])
def test_demo_toggle_plan_and_execute_are_separate(monkeypatch, robot):
    capture_status(monkeypatch)
    calls = []
    status = dict(can_hug=True, robot_hug_target=robot, phase="idle", hug_demo_available=True)
    panel = NS(state=NS(target_x=8., target_y=9., target_z=10.), _hug_diameter_mm=80,
               service=NS(session=NS(service_value=lambda *_: status),
                          start_manual_hug=lambda *a, **kw: calls.append(a),
                          execute_arm_trajectory=lambda *a, **kw: calls.append(a)))
    ik.imgui.checkbox = lambda label, old: (True, label == "Demo Mode")
    ik._draw_curobo(panel)
    assert panel._hug_demo and not calls
    ik.imgui.tree_node = lambda _: False
    ik.imgui.button = lambda label, width: label == "Plan Hug"
    ik._draw_curobo(panel)
    assert calls == [(None, 100, robot, "oct27-wrap-100")]
    panel._curobo_action = {}
    status.update(phase="ready", robot_hug_plan=robot, hug_demo=True, hug_demo_sim=not robot,
                  plan_id="demo", preview={"plan_id": "demo"}, hug_diameter_mm=100)
    ik.imgui.button = lambda label, width: label == "Execute Policy"
    ik._draw_curobo(panel)
    assert calls[-1] == ("demo", 100)


def test_failure_origin_is_from_pilot_not_latest_ui_action(monkeypatch):
    messages = capture_status(monkeypatch)
    ik.imgui.tree_node = lambda _: False
    status = dict(phase="failed", reason="overcurrent",
                  failure_origin=dict(request_id="execute-one", failed_utc="2026-12-22T09:34:26Z"))
    panel = NS(service=NS(session=NS(service_value=lambda *_: status)),
               _curobo_action=dict(name="plan_arm_to_target", request_id="other"))
    ik._draw_curobo(panel)
    assert "Pilot failure 2026-12-22T09:34:26Z [execute-one]" in messages
    assert "overcurrent" in messages
    assert not any("other" in line for line in messages)


def test_position_ik_warmup_is_visible_with_details_closed(monkeypatch):
    messages = capture_status(monkeypatch)
    ik.imgui.tree_node = lambda _: False
    report = dict(stage='position_ik_warmup', elapsed_s=4.5, cache='restored')
    status = dict(available=True, phase='idle', planner_startup=report)
    panel = NS(service=NS(session=NS(service_value=lambda *_: status)))
    ik._draw_curobo(panel)
    assert any('Warming position IK' in m and '4.5 s' in m and 'restored' in m for m in messages)
    report.update(stage='failed', reason='CUDA unavailable')
    ik._draw_curobo(panel)
    assert 'CUDA unavailable' in messages


@pytest.mark.parametrize("phase", ["executing", "settling"])
def test_worker_exit_does_not_hide_active_execution_or_show_planning_time(monkeypatch, phase):
    messages = capture_status(monkeypatch)
    ik.imgui.tree_node = lambda _: False
    startup = dict(stage="stopped", elapsed_s=25., reason="cuRobo worker exited")
    status = dict(phase=phase, stage="Waiting for feedback", elapsed_s=8., execution_elapsed_s=1.5,
                  planner_startup=startup)
    panel = NS(service=NS(session=NS(service_value=lambda *_: status)))
    ik._draw_curobo(panel)
    assert any("Worker stopped" in line for line in messages)
    assert any("Check Pilot and GPU status" in line for line in messages)
    assert any("Waiting for feedback" in line and "execution elapsed: 1.5 s" in line for line in messages)
    assert not any("planning elapsed" in line or "Startup failed" in line for line in messages)


@pytest.mark.parametrize("phase,stage,reason", [
    ("planning", "Checking Robot Hug with cuRobo", ""),
    ("failed", "Planning failed during collision checks", "Claw intersects floor"),
    ("failed", "saved path preflight failed", "saved trajectory checksum mismatch"),
    ("failed", "Execution failed during Streaming timed path (waypoint 3)", "stale feedback"),
    ("cancelled", "cancelled", "operator cancelled"),
    ("completed", "Sim hug trajectory completed", ""),
])
def test_curobo_stage_visible_when_collapsed(monkeypatch, phase, stage, reason):
    messages = capture_status(monkeypatch)
    ik.imgui.tree_node = lambda _: False
    status = dict(phase=phase, available=True, stage=stage, reason=reason, elapsed_s=8., execution_elapsed_s=0.,
                  planner_startup=dict(stage="ready", elapsed_s=11.5))
    panel = NS(service=NS(session=NS(service_value=lambda *_: status)))
    ik._draw_curobo(panel)
    assert any(stage in message for message in messages)
    assert any(line.startswith(f"Arm trajectory | {phase}") for line in messages)
    assert any(line.startswith("cuRobo | Planner ready") for line in messages)
    assert any("planning elapsed: 8.0 s" in line for line in messages) == (phase == "planning")
    assert not any("execution elapsed" in line for line in messages)
    if reason:
        assert reason in messages
    if stage == "saved path preflight failed":
        assert any("model, world and motor mapping" in message for message in messages)
    assert any('Replan' in message for message in messages) == (phase == 'failed')


@pytest.mark.parametrize("online,age", [(False, .01), (True, .351)])
@pytest.mark.parametrize("clicked", ["Plan", "Execute", "Stop"])
def test_stale_planner_snapshot_hides_readiness_but_preserves_stop(monkeypatch, online, age, clicked):
    messages = capture_status(monkeypatch)
    ik.imgui.button = lambda name, width: name == clicked
    calls = []
    status = dict(available=True, phase="ready", plan_id="old",
                  planner_startup=dict(stage="ready", elapsed_s=2.))
    session = NS(status=NS(pilot_online=online, last_snapshot_age_s=age), service_value=lambda *_: status)
    service = NS(session=session, cancel_arm_trajectory=lambda **kwargs: calls.append("Stop"))
    ik._draw_curobo(NS(service=service))
    assert calls == (["Stop"] if clicked == "Stop" else [])
    assert any("Motion is unconfirmed" in msg for msg in messages)
    assert not any("ready" in msg for msg in messages)


@pytest.mark.parametrize("age,online", [(.01, True), (.351, True), (.01, False)])
def test_status_tab_shows_fresh_planner_error_without_controls(monkeypatch, age, online):
    from elesim_ui import workspace

    messages = capture_status(monkeypatch)
    ik.imgui.button = lambda *args: pytest.fail("Status must not draw motion buttons")
    reason = "CUDA disabled by Pilot device selection"
    status = dict(phase="idle", available=True,
                  planner_startup=dict(stage="failed", reason=reason, elapsed_s=0.))
    session = NS(status=NS(pilot_online=online, last_snapshot_age_s=age),
                 service_value=lambda *_: status)
    panel = NS(service=NS(session=session))
    report = workspace._TABS["Status"][0]
    report(panel)
    if online and age <= .35:
        assert reason in messages
        assert any("Select a GPU for Pilot" in m for m in messages)
    else:
        assert reason not in messages
        assert any("Motion is unconfirmed" in m for m in messages)
    messages.clear()
    status.update(phase="failed", stage="saved path preflight failed",
                  reason="saved trajectory checksum mismatch",
                  planner_startup=dict(stage="ready", elapsed_s=12.))
    report(panel)
    fresh = online and age <= .35
    assert any("Planner ready" in m for m in messages) == fresh
    assert ("saved trajectory checksum mismatch" in messages) == fresh
    assert any("model, world and motor mapping" in m for m in messages) == fresh


@pytest.mark.parametrize("online", [True, False])
def test_status_tab_reports_dropped_callback_without_opening_manual(monkeypatch, online):
    messages = capture_status(monkeypatch)
    session = NS(status=NS(pilot_online=online, last_snapshot_age_s=.01),
                 service_value=lambda *_: dict(phase="idle", available=True))
    action = dict(name="execute_arm_trajectory", pending=True, request_id="exec-1",
                  callback_dropped=NS(is_set=lambda: True))
    panel = NS(service=NS(session=session), _curobo_action=action)
    ik.draw_trajectory_status(panel)
    assert not action["pending"]
    assert any("Outcome unconfirmed: UI callback queue full" in m for m in messages)
    assert any("exec-1" in m for m in messages)
