"""Deterministic Sim telemetry and control probe checks without a DDS participant."""
import json
from dataclasses import replace
from pathlib import Path
import threading
import time
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from elesim_pilot import connection
from elesim_pilot.pick.client import ControlClient
from elesim_pilot.robot.arm.manual_collision import ManualArmCollision
from elesim_sim.config import load_app_config
from elesim_sim.control_state import SimulationStateSource
from workbench.tests.system import measure_slam_step, slam_step_control as probe
from workbench.tests.system import slam_step_insertion as duct
from workbench.tests.system import slam_step_walk as walk


# Display [240,180,10,10] in the remote Sim profile. The last bend is
# reversed, and the stage retracts one millimetre per two motor degrees.
HOME = np.array([-.12, 0., np.deg2rad(-34), np.deg2rad(34)])
EXCURSION = np.array([.015, .25, .03, -.025])
ROOT = Path(__file__).resolve().parents[3]


def _feedback(step=100, stamp=10., **kwargs):
    body = dict(q=HOME.tolist(), q_source="simulated", measurement_monotonic_s=stamp,
                measurement_time_s=1000.+stamp, go2_base_timestamp_s=1000.+stamp,
                sim_step_count=step, sim_time_s=step*.01, go2_base_sim_time_s=step*.01,
                go2_base_pos=[1., 2., .42], go2_base_rpy=[0., 0., np.pi/2],
                go2_base_lin_vel_body=[0.]*3, go2_base_ang_vel=[0.]*3)
    return {**body, **kwargs}


@pytest.mark.parametrize("change", [
    {"q_source": "measured"}, {"q": [0.]*3}, {"q": [0., 0., 0., np.nan]},
    {"measurement_monotonic_s": 10.1}, {"measurement_monotonic_s": 9.6},
    {"go2_base_timestamp_s": 1009.9}, {"go2_base_sim_time_s": .99},
    {"go2_base_lin_vel_body": [.008, .008, 0.]}, {"go2_base_ang_vel": [0., 0., .051]},
    {"go2_controller_fault": "fault"}, {"safety_fault": True},
])
def test_reject_unsafe_or_inconsistent_feedback(change):
    with pytest.raises(ValueError, match="coherent stationary Sim"):
        probe._check_feedback(_feedback(**change), now=10.)


def _loopback(**changes):
    return SimpleNamespace(**(dict(system_id="slam_step_test", discovery_mode="static",
                                   network_interface="lo", static_peers=("127.0.0.1",)) | changes))


def _walking_feedback(step, x, stage="stand", **changes):
    return _feedback(step, **(dict(go2_base_pos=[x, 0., .32], go2_base_rpy=[0.]*3,
                                   go2_locomotion_stage=stage) | changes))


def _exercise(tmp_path, monkeypatch, *, moving=True, fault=None, walking=False, vent=False):
    """Drive real Pilot admission, feedback and manual sending synchronously."""
    monkeypatch.chdir(ROOT)
    cfg = load_app_config("payload/config/sim/config.yaml", mode="remote")
    phases = walking or vent
    phase_start = SimpleNamespace(value=-1 if vent else 3) if phases else None
    source, peer = ("sim_slam_step_test", "pilot_slam_step_test") if phases else ("sim", "pilot")
    if phases:
        monkeypatch.setenv("ROS_LOCALHOST_ONLY", "1")
    clock = Mock(wraps=time)
    clock.monotonic.return_value = 10.
    monkeypatch.setattr(probe, "time", clock)
    monkeypatch.setattr(connection, "time", clock)
    sink, wire = threading.Event(), Mock()
    stop = Mock()
    stop.is_set.return_value = False
    stop.wait.side_effect = [False, True]
    checked = []
    require = ManualArmCollision.require_path

    def check(guard, start, goal, world, body, *, previous):
        checked.append((start, goal, world, body, previous))
        if fault == "collision":
            raise ValueError("blocked path")
        require(guard, start, goal, world, body, previous=previous)

    def start(conn):
        assert isinstance(conn.state_sink, ControlClient)
        assert conn.state_sink.cfg == cfg.mapping_config
        conn.thread = Mock()
        conn.thread.is_alive.side_effect = lambda: not conn.stop_event.is_set()
        conn._connection_thread_ident = threading.get_ident()
        conn._active_endpoint = wire
        conn.endpoints = [dict(endpoint_id=source, instance_id="boot",
                               role="robot" if fault == "role" else "sim")]

        def send(kind, payload, lease="test"):
            conn.handle_envelope(wire, SimpleNamespace(
                message_type=kind, source_id=source, source_boot_id="boot", lease_id=lease,
                payload=payload, seq=1, trace_context={}))
            conn.control_tick()

        conn.control_tick()  # no grant
        send("target_selected", dict(target_id=source, lease_id="test"))
        send("telemetry", _feedback(80, 9.99))  # queued before grant
        send("telemetry", _feedback(90, 10.), lease="old")
        assert not sink.is_set() and not wire.send.called
        if vent:
            # Feed each target back one telemetry period later, preserving
            # Pilot route checks and the stock collision guard on every step.
            q = HOME
            for step in range(100, 1341, 5):
                if step == 740:
                    phase_start.value = step
                now = 10. + (step-99)*.01
                clock.monotonic.return_value = now
                send("telemetry", _walking_feedback(step, 0., q=q.tolist(), stamp=now-.005))
                if fault:
                    return
                assert sink.is_set() == (step >= 625)
                q = checked[-1][1]
            return
        clock.monotonic.return_value = 10.06
        send("telemetry", _walking_feedback(100, 0., stamp=10.05) if walking else _feedback(100, 10.05))
        conn.control_tick()  # duplicate step
        if fault == "renewal":
            conn.lease_id = "changed"
        clock.monotonic.return_value = 10.11
        if walking:
            send("telemetry", _walking_feedback(105, .01, stamp=10.05 if fault == "stale" else 10.1))
        else:
            send("telemetry", _feedback(95 if fault == "reset" else 105, 10.1))
        if not fault and moving:
            assert conn.state_sink.last_commanded_q.theta2_rad == pytest.approx(
                checked[-1][1][-1])

    monkeypatch.setattr(connection.PilotConnection, "start", start)
    monkeypatch.setattr(ManualArmCollision, "require_path", check)
    probe._client(_loopback() if phases else None, source, "other" if fault == "boot" else "boot",
                  peer, tmp_path, cfg.mapping_config, cfg.spawn_config.go2_mount_offset_m, moving,
                  sink, stop, phase_start, vent)
    assert sink.is_set()
    return checked, wire.send.call_args_list, json.loads((tmp_path/"control.json").read_text())


@pytest.mark.parametrize("moving", [False, True])
def test_control_client_uses_sim_calibration_and_fresh_frames(tmp_path, monkeypatch, moving):
    checked, calls, log = _exercise(tmp_path, monkeypatch, moving=moving)
    assert not log["errors"]
    assert [row["step"] for row in log["received"]] == [100, 105]
    assert len(checked) == len(calls) == len(log["sent"]) == (2 if moving else 0)
    if moving:
        q, goal, world, body, previous = checked[0]
        np.testing.assert_allclose(q, HOME)
        np.testing.assert_allclose(previous, HOME)
        np.testing.assert_allclose(goal, HOME + .5*EXCURSION)
        np.testing.assert_allclose(checked[1][-1], goal)
        np.testing.assert_allclose(body[:3, 3], [.315, 0., .087])
        np.testing.assert_allclose(world[:3, 3], [1., 2.315, .507])
        np.testing.assert_allclose(world[:3, 0], [0., 1., 0.], atol=1e-12)
        assert calls[0].args == ("motion_command",)
        assert calls[0].kwargs == dict(target_id="sim", lease_id="test",
            payload=dict(command="target", source="slider", q=goal.tolist()))
        np.testing.assert_allclose(probe._target(HOME, 2.), HOME + EXCURSION)
        np.testing.assert_allclose(probe._target(HOME, 4.), HOME)


@pytest.mark.parametrize("fault,reason,sent", [
    ("boot", "different Sim boot", 0), ("role", "non-Sim route", 0),
    ("renewal", "control route changed", 1), ("reset", "simulation restarted", 1),
    ("collision", "blocked path", 0),
])
def test_control_fault_stops_further_sends(tmp_path, monkeypatch, fault, reason, sent):
    with pytest.raises(RuntimeError, match=reason):
        _exercise(tmp_path, monkeypatch, fault=fault)
    log = json.loads((tmp_path/"control.json").read_text())
    assert len(log["sent"]) == sent
    assert reason in log["errors"][0]


def test_walk_uses_same_measured_guard_route_and_real_sim_teleop_expiry(tmp_path, monkeypatch):
    checked, calls, log = _exercise(tmp_path, monkeypatch, walking=True)
    assert not log["errors"] and len(checked) == len(calls) == 2
    cfg = load_app_config("payload/config/sim/config.yaml", mode="remote")
    walk.require_profile(SimpleNamespace(fixed=False, media=True, steps=500), cfg, cfg.sim_config)
    clock = Mock(return_value=1.)
    state = SimulationStateSource(cfg.mapping_config, clock=clock, home_gait_enabled=True)
    for index, call in enumerate(calls):
        payload = call.kwargs["payload"]
        assert call.args == ("motion_command",)
        assert call.kwargs["target_id"] == "sim_slam_step_test" and call.kwargs["lease_id"] == "test"
        expected = [0.09 if index else 0., 0., 0.]
        assert payload["go2_vel"] == log["sent"][index]["go2_vel"] == expected
        assert payload["source"] == "go2_teleop"
        np.testing.assert_allclose(payload["q"], checked[index][1])
        assert state.apply_command(payload) == "target"
        assert state.gait_motion()[:2] == (tuple(expected), None)
    clock.return_value = 1.5
    assert state.go2_vel() == (0., 0., 0.)


@pytest.mark.parametrize("fault,reason", [
    ("role", "non-Sim"), ("boot", "Sim boot"), ("renewal", "route changed"),
    ("stale", "clock did not advance"), ("collision", "blocked path"),
])
def test_walk_refuses_unverified_control_before_moving(tmp_path, monkeypatch, fault, reason):
    with pytest.raises(RuntimeError, match=reason):
        _exercise(tmp_path, monkeypatch, walking=True, fault=fault)
    rows = json.loads((tmp_path/"control.json").read_text())["sent"]
    assert not any(row["go2_vel"][0] for row in rows)


def test_walking_requires_isolated_profile_and_sim_peer(monkeypatch):
    monkeypatch.setenv("ROS_LOCALHOST_ONLY", "1")
    peers = ("sim_slam_step_test", "pilot_slam_step_test")
    for change in (dict(network_interface="eth0"), dict(discovery_mode="dynamic"),
                   dict(static_peers=("127.0.0.1", "host")), dict(system_id="ordinary")):
        with pytest.raises(ValueError, match="loopback"):
            walk.require_loopback(_loopback(**change), *peers)
    with pytest.raises(ValueError, match="loopback"):
        walk.require_loopback(_loopback(), "robot_slam_step_test", peers[1])
    monkeypatch.delenv("ROS_LOCALHOST_ONLY")
    with pytest.raises(ValueError, match="loopback"):
        walk.require_loopback(_loopback(), *peers)
    cfg = load_app_config(str(ROOT/"payload/config/sim/config.yaml"), mode="remote")
    opts = dict(fixed=False, media=True, steps=500)
    for change in (dict(fixed=True), dict(media=False), dict(steps=499)):
        with pytest.raises(ValueError, match="mobile Sim"):
            walk.require_profile(SimpleNamespace(**(opts | change)), cfg, cfg.sim_config)
    with pytest.raises(ValueError, match="mobile Sim"):
        walk.require_profile(SimpleNamespace(**opts), cfg, SimpleNamespace(use_hardware=True))


def test_walk_only_in_measured_windows_and_distance_brake_latches():
    trial = probe.Trial.__new__(probe.Trial)
    trial.phase_start = SimpleNamespace(value=-1)
    driver = walk.Walk(trial.phase_start)

    def speed(step, x=0., stage="stand"):
        velocity, _ = driver.sample(_walking_feedback(step, x, stage))
        assert velocity[1:] == [0., 0.]
        return velocity[0]

    assert speed(200) == 0.
    trial.set_phase("quiet", 210)
    assert speed(309) == 0.
    assert speed(410) == .09
    assert speed(560, .175, "walk") == 0.
    trial.set_phase("restart", 610)
    assert speed(712) == 0.
    trial.set_phase("off", 720)
    assert speed(819) == 0.
    assert speed(820, stage="to_stand") == 0.
    assert speed(821) == speed(955, .17, "walk") == .09
    assert speed(1000, .225, "walk") == speed(1004, .21, "walk") == 0.
    trial.set_phase("admission", 1220)
    assert speed(1370, .21) == 0.
    trial.set_phase("on", 1400)
    assert speed(1500, .21) == speed(1749, .4, "walk") == .09
    assert speed(1750, .4, "walk") == 0.
    assert speed(2200, .4) == 0.


@pytest.mark.parametrize("change", [
    dict(go2_base_pos=[.7, 0., .32]), dict(go2_base_pos=[0., .4, .32]),
    dict(go2_base_pos=[0., 0., .05]), dict(go2_base_rpy=[0., .6, 0.]),
    dict(go2_base_lin_vel_body=[0., np.nan, 0.]), dict(go2_base_ang_vel=[0., 8., 0.]),
    dict(go2_locomotion_stage="fault"),
])
def test_walk_refuses_invalid_or_off_course_feedback(change):
    with pytest.raises(ValueError, match="simulated walk"):
        walk.Walk(SimpleNamespace(value=0)).sample(_walking_feedback(200, 0., **change))


def test_walk_summary_requires_measured_travel_admissions_and_settled_stop():
    samples = [dict(position=[x, 0., .32], stage=stage, linear=[0.]*3)
               for x, stage in [(0., "stand"), (.02, "walk"), (.08, "walk"), (.1, "stand")]]
    commands = [dict(go2_vel=[x, 0., 0.]) for x in (0., .09, .09, 0.)]
    result = walk.summarize("off", samples, commands)
    assert result["forward_m"] == .1 and result["walk_samples"] == result["forward_commands"] == 2
    for rows, inputs in [(samples, commands[:-1]), (samples, commands[:1]*4),
                         (samples[:-1], commands), (samples[:1]*4, commands),
                         (samples[:3]+[dict(samples[-1], position=[.31, 0., .32])], commands)]:
        with pytest.raises(AssertionError):
            walk.summarize("on", rows, inputs)
    assert walk.summarize("quiet", samples, commands) == result
    with pytest.raises(AssertionError):
        walk.summarize("quiet", samples, commands[:1]*4)
    with pytest.raises(AssertionError):
        walk.summarize("warmup", samples, commands)


def test_vent_uses_guarded_slider_route_and_reports_measured_stop(tmp_path, monkeypatch):
    from elesim_sim.simulation.arm_clearance import ArmClearance

    checked, calls, log = _exercise(tmp_path, monkeypatch, vent=True)
    assert not log["errors"] and len(checked) == len(calls) == len(log["sent"])
    cfg = load_app_config("payload/config/sim/config.yaml", mode="remote")
    data = ROOT/"payload/data/models"
    guard = ArmClearance(data/"planning/zed-mini", cfg.spawn_config, assembly=data/"assemblies/zed-mini")
    state = SimulationStateSource(cfg.mapping_config, arm_clearance=guard, linear_velocity_enabled=True)
    for check, call, row in zip(checked, calls, log["sent"], strict=True):
        assert call.args == ("motion_command",)
        assert call.kwargs == dict(target_id="sim_slam_step_test", lease_id="test",
            payload=dict(command="target", source="slider", q=row["q"]))
        np.testing.assert_array_equal(row["q"], check[1])
        assert state.apply_command(call.kwargs["payload"]) == "target"
        assert state.go2_vel() == (0., 0., 0.)
    trial = probe.Trial.__new__(probe.Trial)
    trial.client, trial.stop = Mock(exitcode=0), threading.Event()
    trial.vent = trial.moving = True
    trial.output = tmp_path
    trial.commands = [dict(row, ok=True) for row in log["sent"]]
    clock = {s["step"]: s["t"] for s in log["received"]}
    stamps = {phase: [dict(t=clock[i]), dict(t=clock[j])] for phase, i, j in
              (("quiet", 635, 685), ("off", 685, 740), ("on", 740, 1340))}
    report = trial.report(stamps)
    for phase in ("quiet", "off"):
        assert report[phase]["vent"]["forward_m"] == 0.
    assert report["on"]["vent"]["forward_m"] == pytest.approx(.12)
    assert report["on"]["vent"]["final_stage"] == "stop"
    assert report["on"]["vent"]["final_span"] == [0.]*4
    assert report["on"]["vent"]["max_gap_steps"] == 5


@pytest.mark.parametrize("fault,reason", [
    ("boot", "Sim boot"), ("role", "non-Sim"), ("collision", "blocked path"),
])
def test_vent_refuses_faults_before_preparation(tmp_path, monkeypatch, fault, reason):
    with pytest.raises(RuntimeError, match=reason):
        _exercise(tmp_path, monkeypatch, vent=True, fault=fault)
    assert not json.loads((tmp_path/"control.json").read_text())["sent"]


def test_vent_clock_holds_before_on_and_stays_within_profile():
    from elesim_sim.robot.arm.rates import command_rates
    from elesim_sim.robot.arm.xm540 import MotorBank, MotorSettings

    cfg = load_app_config(str(ROOT/"payload/config/sim/config.yaml"), mode="remote")
    sim = replace(cfg.sim_config, cpu_physics=True)
    opts = SimpleNamespace(fixed=True, steps=600)
    duct.require_profile(opts, cfg, sim)
    for change in (dict(cpu_physics=False), dict(use_hardware=True), dict(arm_motor_profile="compliant")):
        with pytest.raises(ValueError, match="fixed CPU"):
            duct.require_profile(opts, cfg, replace(sim, **change))
    rates = command_rates(cfg.sim_param, cfg.mapping_config)
    bank = MotorBank(cfg.sim_param, cfg.mapping_config, rates, MotorSettings.from_config(sim))
    trial = probe.Trial.__new__(probe.Trial)
    trial.vent, trial.phase_start = True, SimpleNamespace(value=-1)
    driver = duct.Insertion(trial.phase_start, HOME)
    q = [HOME]
    transitions = {550: "drain", 650: "quiet", 750: "restart", 850: "off", 950: "admission", 1100: "on"}
    for step in range(1701):
        if step in transitions:
            trial.set_phase(transitions[step], step)
        q.append(driver.sample(_walking_feedback(step, 0.), q[-1])[0])
    q = np.asarray(q[1:])
    assert np.all(q[500:1126] == [-.125, 0., 0., 0.])
    assert np.all(q[1625:] == [-.005, 0., 0., 0.])
    assert np.all(q[500:, 1:] == 0.) and np.all(np.diff(q[500:, 0]) >= 0.)
    speed = np.diff(q, axis=0) / .01
    accel = np.diff(speed, axis=0) / .01
    assert np.all(abs(speed) < rates) and np.all(abs(accel) < bank.accel)
    assert speed[:, 0].max() == pytest.approx(.045, abs=1e-6)
    assert np.max(abs(accel[:, 0])) < .0278


def test_vent_requires_measured_alignment_and_fixture_origin():
    clock = SimpleNamespace(value=-1)
    driver = duct.Insertion(clock, HOME)
    with pytest.raises(ValueError, match="fixture origin"):
        driver.sample(_walking_feedback(100, .1), HOME)
    driver.sample(_walking_feedback(110, 0.), HOME)
    driver.sample(_walking_feedback(700, 0.), HOME)
    assert not driver.ready
    clock.value = 710
    with pytest.raises(RuntimeError, match="before measured"):
        driver.sample(_walking_feedback(720, 0.), HOME)
    clock.value = -1
    with pytest.raises(RuntimeError, match="failed to hold"):
        driver.sample(_walking_feedback(920, 0.), HOME)


def test_vent_rejects_missing_measured_stop_and_non_slide_commands():
    samples = [dict(step=i, stage="insert" if i < 525 else "stop", q=[x, 0., 0., 0.])
               for i, x in [(0, -.125), (275, -.065), (540, -.005), (565, -.005)]]
    targets = [dict(q=s["q"]) for s in samples]
    duct.summarize("on", samples, targets)
    for changes in (dict(go2_vel=[0.]*3), dict(q=[-.065, .01, 0., 0.]), dict(q=[-.003, 0., 0., 0.])):
        with pytest.raises(AssertionError):
            duct.summarize("on", samples, [targets[0], targets[1] | changes, *targets[2:]])
    for last in (dict(stage="insert"), dict(q=[-.010, 0., 0., 0.]), dict(step=545)):
        with pytest.raises(AssertionError):
            duct.summarize("on", [*samples[:-1], samples[-1] | last], targets)


def _report(tmp_path, *, moving=True, excursion=EXCURSION, admitted=2, ok=True):
    trial = probe.Trial.__new__(probe.Trial)
    trial.client = Mock(exitcode=0)
    trial.stop = threading.Event()
    trial.moving, trial.output = moving, tmp_path
    samples = [dict(t=t, stamp=t-age, q=(HOME+offset).tolist())
               for t, age, offset in [(1., .01, 0.), (1.5, .03, excursion), (2., .20, 1.)]]
    trial.commands = [dict(t=row["t"], ok=ok) for row in samples[:admitted]]
    probe._save(tmp_path/"control.json", dict(received=samples, errors=[], sent=trial.commands))
    return trial.report({"on": (dict(t=1.), dict(t=2.))})["on"]


@pytest.mark.parametrize("moving", [False, True])
def test_report_uses_half_open_windows_and_measured_excursion(tmp_path, moving):
    report = _report(tmp_path, moving=moving, excursion=EXCURSION if moving else 0.,
                     admitted=3 if moving else 0)
    assert report["received"] == 2
    assert report["sent"] == report["admitted"] == (2 if moving else 0)
    np.testing.assert_allclose(report["age_ms"], [20., 29., 29.8, 30.])
    np.testing.assert_allclose(report["span"], abs(EXCURSION) if moving else 0.)


@pytest.mark.parametrize("changes", [
    dict(excursion=[0., .25, 0., 0.]), dict(excursion=[.015, 0., 0., 0.]),
    dict(admitted=1), dict(ok=False),
])
def test_report_rejects_missing_excursion_or_admission(tmp_path, changes):
    with pytest.raises(AssertionError):
        _report(tmp_path, **changes)


def test_step_summary_separates_control_cost_and_deadline_misses():
    rows = [dict(phase=phase, feedback=ms, tip_readback=1., start_lag=-1., late_at_end=2.)
            for phase, ms in [("on", 10.), ("off", 80.), ("on", 11.)]]
    on = measure_slam_step.summarize(rows, {"on": [dict(t=0., observer=9),
                                                  dict(t=.02, observer=10)]})["on"]
    assert on["steps"] == 2 and on["hz"] == 100.
    assert on["counts"] == {"observer": 1}
    assert on["ms"]["feedback"]["over_10ms"] == 1
    assert on["ms"]["feedback"]["p50"] == 10.5
    assert on["ms"]["tip_readback"]["p50"] == 1.
