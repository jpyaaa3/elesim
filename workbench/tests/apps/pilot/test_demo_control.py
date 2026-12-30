"""Demo path from typed operator intent through the native manual guard."""
from pathlib import Path
import threading
import time

import numpy as np
import pytest

from elesim_protocol import make_envelope
from elesim_pilot.demo_cycle import DemoTrajectory
from elesim_pilot.demo_control import DemoArm, DemoConnection, DemoControl
from elesim_pilot.pick import ControlClient
from elesim_pilot.robot.arm.iklib.solver import load_solver_context


ROOT = Path(__file__).resolve().parents[4] / "payload"
HOME = [-.12, 0., -np.deg2rad(34.), np.deg2rad(34.)]


class Endpoint:
    def __init__(self):
        self.sent = []

    def send(self, kind, **kwargs):
        self.sent.append((kind, kwargs))
        return make_envelope(kind, "pilot", target_id=kwargs.get("target_id", "robot"),
                             payload=kwargs.get("payload", {}), seq=len(self.sent))


def make_control(library, *, trajectory_cls=DemoTrajectory, clock=time.monotonic, planner_factory=None):
    bundle, context = load_solver_context(str(ROOT / "config/pilot/config.yaml"))
    link = ControlClient(cfg=bundle.mapping_config)
    arm = DemoArm(bundle, context, link)
    c = DemoConnection(pilot_id="pilot", initial_target="robot", ui_id="ui",
                       mapping=bundle.mapping_config, state_sink=link)
    c._active_endpoint = Endpoint()
    c._connection_thread_ident = threading.get_ident()
    c.operator_boot = "ui-boot"
    c.active_target, c.lease_id = "robot", "lease"
    c.endpoints = [{"endpoint_id": "robot", "role": "robot", "instance_id": "boot",
                    "capabilities": ["arm.demo-measured.v1"]}]
    c._known_robots["robot"] = c.endpoints[0]
    link.peer_connected(True)
    link.target_changed("robot")
    executor = trajectory_cls(c, arm, arm.state, model_dir=ROOT/"data/models/planning/zed-mini",
                              world_path=ROOT/"config/pilot/world.yaml", clock=clock,
                              planner_factory=planner_factory)
    demo = DemoControl(arm, c, executor, bundle.hardware_config, wire={}, clock=clock, library=library)
    sample(demo, stamp=1.)
    sample(demo, stamp=1.01)
    return demo


def sample(demo, *, q=HOME, stamp=1.02, lease="lease", boot="boot", **changes):
    from dataclasses import replace
    c = demo._connection
    raw = dict(q=list(q), device="fake", q_source="measured", torque_enabled=True,
               measurement_time_s=stamp, measurement_monotonic_s=stamp, claw_closed=False,
               hardware_read_failures=0, lease_active=True, go2_pose_source="measured",
               imu_model=dict(id="identity", version=1),
               go2=dict(timestamp=stamp, position=[0., 0., .32], rpy=[0.]*3,
                        leg_q=[0.]*12, linear_velocity_body=[0.]*3, angular_velocity=[0.]*3),
               motor_currents_ma={str(i): 0 for i in range(1, 5)},
               motor_current_limits_ma={str(i): 4400 for i in range(1, 5)})
    raw.update(changes)
    message = make_envelope("telemetry", "robot", target_id="pilot", seq=1, payload=raw)
    c._handle_envelope(c._active_endpoint, replace(message, source_boot_id=boot, lease_id=lease))


def view(control):
    previous = getattr(control, "_test_display", "")
    response = control.dispatch({"operation": "view_snapshot", "request_id": "read",
                                 "kwargs": {"displayed_ticket": previous} if previous else {}})
    assert response["ok"], response
    control._test_display = response["result"]["service"]["demo_ticket"]
    return response["result"]["service"]


def send(control, action, **kwargs):
    return control.dispatch(dict(operation="service_call", name="demo_control",
                                 request_id="press", kwargs=dict(action=action, **kwargs)))


@pytest.fixture
def demo(manual_library):
    return make_control(manual_library)


def test_sport_is_manual_only_and_robot_capability_and_route_bound(demo):
    from elesim_protocol import CAPABILITY_GO2_SIT, CAPABILITY_MOTION_GO2
    from elesim_protocol.exhibition import SPORT_CAPABILITY
    c = demo._connection
    caps = c.endpoints[0]["capabilities"]
    def press(action, **kwargs):
        return send(demo, action, ticket=view(demo)["demo_ticket"], **kwargs)
    sample(demo, torque_enabled=False)
    assert not press("sport_move", velocity=[.8, 0., 0.])["ok"]
    caps.extend((CAPABILITY_MOTION_GO2, SPORT_CAPABILITY))
    assert not press("sport_pose", pose="sit_down")["ok"]
    caps.append(CAPABILITY_GO2_SIT)
    assert press("sport_pose", pose="sit_down")["ok"]
    assert press("sport_move", velocity=[.8, 0., 0.])["ok"]
    assert not press("torque_on")["ok"]
    assert send(demo, "sport_stop")["ok"]
    sent = [fields["payload"] for name, fields in c._active_endpoint.sent]
    assert len(sent) == 3
    assert all(m["demo_sample_s"] == 1.02 and m["source"] == "demo_sport" for m in sent)
    assert sent[0]["go2_sport_pose"] == "sit_down"
    assert sent[1]["go2_vel"] == [.8, 0., 0.] and sent[2]["go2_vel"] == [0.]*3
    assert press("torque_on")["ok"]


def test_reset_on_robot_is_refused_even_with_a_fresh_display(demo):
    ticket = view(demo)["demo_ticket"]
    assert not send(demo, "reset_sim", ticket=ticket)["ok"]
    assert not demo._connection._active_endpoint.sent


def test_sim_only_never_selects_a_robot_or_a_standard_sim():
    from elesim_protocol import DdsRuntimeSettings
    from elesim_protocol.exhibition import SIM_CAPABILITY, SIM_SYSTEM
    link = ControlClient()
    c = DemoConnection(pilot_id="pilot-main", initial_target="sim-default", ui_id="ui-main",
                       mapping=link.cfg, state_sink=link,
                       dds_settings=DdsRuntimeSettings(system_id=SIM_SYSTEM, domain_id=44))
    c.endpoints = [dict(endpoint_id="robot-go2", role="robot", capabilities=["arm.demo-measured.v1"]),
                   dict(endpoint_id="sim-default", role="sim", capabilities=["simulation.timed_arm.v1"])]
    assert not c.motion_targets
    c.endpoints[1]["capabilities"].append(SIM_CAPABILITY)
    assert c.motion_targets == [c.endpoints[1]]
    c.endpoints[1]["endpoint_id"] = "other"
    assert not c.motion_targets


def test_fixture_and_robot_are_exclusive(demo):
    from elesim_protocol import DdsRuntimeSettings
    c = demo._connection
    assert len(c.motion_targets) == 1
    c.endpoints[0]["capabilities"].append("demo.fixture.v1")
    assert not c.motion_targets
    c.dds_settings = DdsRuntimeSettings(system_id="elesim_demo_trial", domain_id=43)
    assert len(c.motion_targets) == 1
    c.endpoints[0]["capabilities"].remove("demo.fixture.v1")
    assert not c.motion_targets


def test_replayed_measurement_cannot_authorize_a_new_lease(demo):
    c = demo._connection
    old = view(demo)["arm_trajectory"]["demo_generation"]
    c.lease_id = "lease-b"
    sample(demo, lease="lease-b", stamp=1.01)
    assert not view(demo)["demo_ticket"]
    sample(demo, lease="lease-b", stamp=1.015)
    assert view(demo)["arm_trajectory"]["demo_generation"] != old
    sample(demo, lease="lease-b", stamp=1.015, q=[0., 0., 0., 0.])
    assert not view(demo)["demo_ticket"]


def test_latched_fault_visible_even_when_sampling_stops_and_lease_changes(demo):
    c = demo._connection
    ticket = view(demo)["demo_ticket"]
    fault = "motor current limit exceeded: ID 2 measured 2859 mA (limit 2500 mA)"
    sample(demo, stamp=1.01, boot="other", safety_fault="wrong boot")
    sample(demo, stamp=1.01, lease="other", safety_fault="wrong lease")
    assert view(demo)["demo_ticket"]
    c.lease_id = "next"
    sample(demo, stamp=1.01, lease="next", safety_fault=fault, torque_enabled=False)
    stopped = view(demo)
    assert stopped["arm_trajectory"]["blocked"] == fault
    assert stopped["current_host_state"].safety_fault == fault
    assert not stopped["demo_ticket"] and not stopped["arm_trajectory"]["arm_command"]["fresh"]
    assert not c.feedback_matches(c.motion_route())
    assert not send(demo, "home", ticket=ticket)["ok"]
    assert not c._active_endpoint.sent
    sample(demo, stamp=1.01, lease="next", safety_fault="")
    assert view(demo)["arm_trajectory"]["blocked"] == fault
    c.lease_id = "third"
    assert view(demo)["arm_trajectory"]["blocked"] == fault
    c.endpoints[0]["instance_id"] = "reboot"
    sample(demo, lease="third", boot="reboot", stamp=.1, safety_fault="", torque_enabled=False)
    sample(demo, lease="third", boot="reboot", stamp=.2, safety_fault="", torque_enabled=False)
    restored = view(demo)
    assert restored["demo_ticket"] and not restored["current_host_state"].safety_fault


@pytest.mark.parametrize("axis", ["1", "2", "3", "4"])
def test_manual_and_automatic_demo_share_arm_limit(demo, axis):
    from elesim_pilot.demo_cycle import require_currents
    for i, ma in enumerate([2500, 2859, -4035, 4399, -4399, 4400, -4400, 4401]):
        currents = {str(j): 0 for j in range(1, 5)}
        currents[axis] = ma
        sample(demo, stamp=1.03 + i*.01, motor_currents_ma=currents)
        data = view(demo)
        assert bool(data["demo_ticket"]) == (abs(ma) < 4400)
        if abs(ma) < 4400:
            assert data["arm_trajectory"]["arm_command"]["limits"][axis] == 4400
            require_currents(demo._connection.trajectory_telemetry)
        else:
            with pytest.raises(RuntimeError, match=f"Motor {axis}"):
                require_currents(demo._connection.trajectory_telemetry)


@pytest.mark.parametrize("axis", ["1", "2", "3", "4"])
def test_demo_keeps_stricter_reported_limits_and_axis_caps(axis):
    from elesim_pilot.demo_cycle import require_currents
    raw = dict(motor_currents_ma={str(i): 0 for i in range(1, 5)},
               motor_current_limits_ma={str(i): 2500 for i in range(1, 5)})
    raw["motor_currents_ma"][axis] = -2500
    with pytest.raises(RuntimeError, match=f"Motor {axis}"):
        require_currents(raw)
    raw["motor_current_limits_ma"][axis] = 5000
    raw["motor_currents_ma"][axis] = 4400
    with pytest.raises(RuntimeError, match=f"Motor {axis}"):
        require_currents(raw)


def test_overcurrent_reason_takes_priority_over_generic_current_rejection(demo):
    fault = "motor current limit exceeded: ID 2 measured 2859 mA (limit 2500 mA)"
    sample(demo, safety_fault=fault, torque_enabled=False,
           motor_currents_ma={"1": 0, "2": 2859, "3": 0, "4": 0})
    stopped = view(demo)
    assert stopped["arm_trajectory"]["blocked"] == fault
    assert not stopped["demo_ticket"]
    assert send(demo, "torque_off")["ok"]


def test_single_axis_measured_roundtrip(demo):
    c = demo._connection
    ticket = view(demo)["demo_ticket"]
    response = send(demo, "slider", axis="linear", value=239., ticket=ticket)
    assert response["ok"], response
    [(kind, envelope)] = c._active_endpoint.sent
    assert kind == "motion_command" and envelope["lease_id"] == "lease"
    goal = envelope["payload"]
    assert goal["source"] == "manual_arm"
    assert goal["demo_sample_s"] == 1.01
    assert goal["q"] == pytest.approx([-.1195, *HOME[1:]])
    assert view(demo)["current_host_state"].q.linear_m == pytest.approx(-.12)
    sample(demo, q=goal["q"])
    assert view(demo)["current_host_state"].q.linear_m == pytest.approx(-.1195)
    assert not send(demo, "slider", axis="linear", value=238., ticket=ticket)["ok"]
    assert len(c._active_endpoint.sent) == 1


@pytest.mark.parametrize("change", ["boot", "lease", "telemetry", "ui", "delay", "stop", "torque"])
def test_fences(demo, change):
    c = demo._connection
    ticket = view(demo)["demo_ticket"]
    assert ticket
    if change == "boot":
        c.endpoints[0]["instance_id"] = "new"
    elif change == "lease":
        c.lease_id = "new"
    elif change == "ui":
        c.operator_boot = "new"
    elif change == "delay":
        demo._clock = lambda: time.monotonic() + 1
    elif change == "stop":
        assert send(demo, "stop")["ok"]
    elif change == "torque":
        sample(demo, torque_enabled=False)
    else:
        c.telemetry_received_at -= 1.
    assert not send(demo, "slider", axis="linear", value=239., ticket=ticket)["ok"]
    assert not any(k == "motion_command" for k, _ in c._active_endpoint.sent)


def test_no_fallback_or_research_operator_calls(demo):
    c = demo._connection
    c.endpoints = [{"endpoint_id": "sim", "role": "sim", "instance_id": "s"}]
    c.active_target = ""
    c._request_desired_target(c._active_endpoint)
    assert c.desired_target == "robot" and not c._active_endpoint.sent
    for name in ("start_manual_hug", "select_endpoint", "apply_partial_control_u", "torque_on"):
        assert not demo.dispatch(dict(operation="service_call", name=name, request_id="bad"))["ok"]


@pytest.mark.parametrize("axis,index,value", [("roll", 1, 181.), ("s1", 2, 11.), ("s2", 3, 11.)])
def test_edit_only_one_measured_axis(demo, axis, index, value):
    response = send(demo, "slider", axis=axis, value=value, ticket=view(demo)["demo_ticket"])
    assert response["ok"], response
    q = demo._connection._active_endpoint.sent[0][1]["payload"]["q"]
    assert q[index] != pytest.approx(HOME[index])
    assert np.delete(q, index) == pytest.approx(np.delete(HOME, index))
    sample(demo, q=q)
    assert view(demo)["arm_trajectory"]["arm_command"]["measured"] == pytest.approx(q)


@pytest.mark.parametrize("action", ["home", "open", "close", "torque_on", "torque_off", "estop"])
def test_manual_operations_need_explicit_intent(demo, action):
    c = demo._connection
    if action == "torque_on":
        sample(demo, torque_enabled=False)
    if action == "estop":
        c.lease_id = ""
    assert not c._active_endpoint.sent
    args = {} if action in {"torque_off", "estop"} else {"ticket": view(demo)["demo_ticket"]}
    reply = send(demo, action, **args)
    assert reply["ok"], reply
    [(kind, envelope)] = c._active_endpoint.sent
    assert kind == "motion_command"
    payload = envelope["payload"]
    if action in {"open", "close"}:
        assert payload["claw_closed"] is (action == "close")
    elif action == "home":
        assert payload["q"] == pytest.approx(HOME)
    else:
        assert payload["command"] == action
        if action == "torque_on":
            assert payload["resume"] is False


class Playback:
    """Simulate endpoint and time. A second checker can reject the real CPU sweep."""

    def __init__(self, library):
        self.now = time.monotonic()
        self.sweeps = []
        self.reject_return = False
        self.demo = make_control(library, clock=lambda: self.now, planner_factory=self.planner)
        self.c = self.demo._connection
        self.path = self.demo._arm_trajectory
        self.sent = self.c._active_endpoint.sent
        self.feedback()

    def planner(self, model_dir, **kwargs):
        from elesim_pilot.robot.arm.curobo import load_planning_model
        _, self.bounds = load_planning_model(model_dir)
        return self

    def set_base(self, base):
        assert base[:3, 3] == pytest.approx([.315, 0., .407])

    def validate_hug_path(self, path, *, start, max_step):
        assert path.shape == (2001, 4)
        assert start == pytest.approx(path[0], abs=1.e-7)
        assert np.all(abs(np.diff(path, axis=0)) <= np.array(max_step) + 1.e-7)
        self.sweeps.append(path)
        if self.reject_return and len(self.sweeps) == 2:
            raise ValueError("blocked reverse sweep")

    def feedback(self, q=HOME, **kwargs):
        sample(self.demo, q=q, stamp=self.now, **kwargs)
        self.c.telemetry_received_at = self.now

    def press(self, action, **kwargs):
        return send(self.demo, action, ticket=view(self.demo)["demo_ticket"], **kwargs)

    def prepare(self):
        assert self.press("prepare")["ok"]
        # Keep the real ControlClient and UI watchdog alive while the C++
        # worker validates both legs on a slower machine.
        deadline = time.monotonic() + 30
        while self.path._worker.is_alive() and time.monotonic() < deadline:
            self.path._worker.join(timeout=.10)
            self.now += .10
            self.feedback()
            view(self.demo)
            self.demo.tick()
        assert not self.path._worker.is_alive()
        self.demo.tick()
        return self.path.status()["plan_id"]

    def begin(self):
        plan = self.prepare()
        assert plan, self.path.status()
        assert self.press("execute", plan_id=plan)["ok"]
        self.demo.tick()
        return plan


@pytest.fixture
def playback(manual_library):
    return Playback(manual_library)


def test_two_distinct_approvals_measured_home_and_no_replay(playback):
    run = playback
    plans = set()
    for _ in range(2):
        offset = len(run.sent)
        plan = run.begin()
        assert plan not in plans
        plans.add(plan)
        assert not run.press("execute", plan_id=plan)["ok"]
        assert not run.press("slider", axis="roll", value=181.)["ok"]
        assert not run.press("sport_move", velocity=[.8, 0., 0.])["ok"]
        assert not run.press("sport_pose", pose="stand_down")["ok"]
        assert send(run.demo, "sport_stop")["ok"]
        assert len(run.sent) == offset + 1
        forward, reverse = run.sweeps[-2:]
        np.testing.assert_array_equal(reverse, forward[::-1])
        expected = np.concatenate([forward, reverse[-1469:]])
        phases = set()
        for i, q in enumerate(expected):
            kind, sent = run.sent[offset+i]
            assert kind == "motion_command" and sent["lease_id"] == "lease"
            assert sent["payload"]["q"] == q.tolist()
            phases.add(run.path.status()["stage"])
            run.now += .01001
            run.feedback(q, motor_currents_ma={"1": 2658, "2": -4035, "3": 4398, "4": -2859})
            if i % 15 == 0:
                view(run.demo)
            run.demo.tick()
        assert {"Approach", "Hold", "Lower and unwrap", "Checked return to Home"} <= phases
        assert run.path.phase == "settling"
        for shift in [.003, 0., 0., 0.]:
            assert run.path.phase == "settling"
            run.now += .01001
            run.feedback([HOME[0]+shift, *HOME[1:]])
            run.demo.tick()
        assert run.path.phase == "completed"
        count = len(run.sent)
        assert not run.press("execute", plan_id=plan)["ok"]
        run.demo.tick()
        assert len(run.sent) == count


def test_one_way_reads_cannot_keep_an_executing_arm_alive(playback):
    run = playback
    run.begin()
    old = view(run.demo)["demo_ticket"]
    for _ in range(6):
        run.now += .10
        run.feedback()
        run.demo.snapshot("ui-boot", displayed_ticket=old)
    assert run.path.phase == "cancelled"
    assert run.sent[-1][0] == "release_target"


def test_reverse_path_must_pass_before_any_start(playback):
    playback.reject_return = True
    assert not playback.prepare()
    assert "blocked reverse" in playback.path.status()["reason"]
    assert not playback.sent


@pytest.mark.parametrize("fault", ["stop", "stale", "lease", "boot", "current", "delay", "ui",
                                   "ui_gap", "tracking", "claw", "missing_current", "lost"])
def test_abort_does_not_send_or_resume(playback, fault):
    run = playback
    plan = run.begin()
    run.now += .011
    if fault == "stop":
        assert send(run.demo, "stop")["ok"]
    elif fault == "stale":
        run.c.telemetry_received_at -= .36
    elif fault == "lease":
        run.c.lease_id = "new"
    elif fault == "boot":
        run.c.endpoints[0]["instance_id"] = "new"
    elif fault == "current":
        run.feedback(motor_currents_ma={"1": 0, "2": 0, "3": -4400, "4": 0})
    elif fault == "missing_current":
        run.feedback(motor_currents_ma={})
    elif fault == "tracking":
        run.feedback([-.10, *HOME[1:]])
    elif fault == "claw":
        run.feedback(claw_closed=True)
    elif fault == "lost":
        run.feedback(lease_active=False)
    elif fault == "delay":
        run.now += .26
        run.feedback()
    elif fault == "ui":
        run.c.operator_boot = "replacement"
        view(run.demo)
    else:
        run.now += .51
        run.feedback()
        view(run.demo)
    run.demo.tick()
    assert run.path.phase in {"cancelled", "failed"}
    run.now += .01
    run.feedback()
    run.demo.tick()
    assert not run.press("execute", plan_id=plan)["ok"]
    assert len([k for k, _ in run.sent if k == "motion_command"]) == 1
    if fault not in {"lease", "boot"}:
        assert run.sent[-1][0] == "release_target"


def test_prepared_plan_lost_when_feedback_lapses(playback):
    plan = playback.prepare()
    assert plan and not playback.sent
    playback.c.telemetry_received_at -= .36
    playback.demo.tick()
    playback.now += .01
    playback.feedback()
    assert not playback.press("execute", plan_id=plan)["ok"]
    assert not playback.sent


def test_calibrated_path_set_respects_mounted_urdf_speeds(tmp_path):
    from elesim_pilot.robot_hug import HugModel, bind_robot_d100, robot_d100_commands
    from elesim_protocol.arm_speed import PhysicalArmLimits, physical_joint_rates
    from elesim_protocol import SimMappingConfig
    from xml.etree import ElementTree

    model = HugModel(ROOT / "data/policies/hug-d100")
    bind_robot_d100(model)
    urdf = ROOT / "data/models/planning/zed-mini/arm.urdf"
    model.validate_robot(urdf)
    limits = [float(e.attrib["velocity"]) for e in ElementTree.parse(urdf).iter("limit")]
    rates = physical_joint_rates(PhysicalArmLimits(), SimMappingConfig(command_direction=(1, 1, 1, -1)))
    assert limits == pytest.approx([*rates[:2], *([rates[2]]*5), *([rates[3]]*5)])
    assert len(model.capture.rows) == 68
    for row in model.capture.rows:
        path = robot_d100_commands(model, row)
        assert np.all(abs(np.diff(path, axis=0)) <= np.asarray(rates)*model.meta["dt_s"])
    changed = tmp_path / "arm.urdf"
    changed.write_bytes(urdf.read_bytes()+b" ")
    with pytest.raises(ValueError, match="configured arm model"):
        model.validate_robot(changed)


@pytest.mark.parametrize("system,target", [
    ("demo", "sim-default"), ("user_sim", "sim-default"),
    ("demo_robot", "robot-go2"), ("elesim_demo", "robot-go2"),
])
def test_instance_manager_initial_sim_target_is_bound_before_discovery(manual_library, tmp_path, system, target):
    import yaml
    from elesim_pilot.exhibition import build
    folder = ROOT / "config/pilot"
    config = yaml.safe_load((folder / "runtime.yaml").read_text())
    config["runtime"]["active_target"] = "sim-default"
    config["dds"]["system_id"] = system
    runtime = tmp_path / "runtime.installed.yaml"
    runtime.write_text(yaml.safe_dump(config))
    connection, path, control = build(folder / "config.yaml", runtime, library=manual_library)
    try:
        assert connection.motion_id == connection.desired_target == target
        assert connection.sim_only is (target == "sim-default")
        assert not connection.motion_targets
    finally:
        path.request_cancel()
        connection.close()
        control.close()
