import hashlib
import shutil
from types import SimpleNamespace as NS

import numpy as np
import pytest

from elesim_pilot.arm_trajectory import ArmTrajectory
from elesim_protocol import SimQ


@pytest.fixture
def rig(tmp_path):
    stamp = [10.0]
    sent, released = [], []
    state = NS(target_x=0., target_y=0., target_z=0., target_vx=1., target_vy=0., target_vz=0., ik_running=False,
               set_q=lambda *q: None)
    host = NS(connected=True, q=SimQ(-.1, 0., 0., 0.), torque_enabled=True,
              safety_fault="", reply_ok=True, reply_reason="", claw_closed=False,
              go2_vel=(0., 0., 0.))
    connection = NS(active_target="robot", lease_id="lease", telemetry_received_at=10.,
                    trajectory_telemetry={"imu_model": {"id": "identity", "version": 1}},
                    endpoints=[dict(endpoint_id="robot", role="robot", instance_id="boot")],
                    state_sink=NS(get_state=lambda: host), clear_pending_motion=lambda: None,
                    send_trajectory_q=lambda q, route: sent.append((q, route)),
                    release_trajectory_route=lambda route: released.append(route))
    service = NS(_visual_busy=lambda: False, _pick_busy=lambda: False, _gaze_busy=lambda: False,
                 pick_e2e_running=lambda: False, wrap_grasp_running=lambda: False,
                 sim_reset_in_progress=False)
    (tmp_path/"world.yml").write_text("{}")
    for name in ("metadata.json", "arm.urdf", "robot.yml"):
        (tmp_path/name).write_text(name)
    runner = ArmTrajectory(connection, service, state, model_dir=tmp_path,
                           world_path=tmp_path/"world.yml", clock=lambda: stamp[0])
    runner._context = lambda h: {"base_world_T": np.eye(4)}
    runner._base = np.eye(4)
    runner._route = runner.route()
    runner._digest_at_plan = runner._digest()
    runner._prepared_at = 10.
    runner._target = [0., 0., 0.]
    runner._start = np.array([-.1, 0., 0., 0.])
    runner._plan = (np.array([[-.1, 0., 0., 0.], [-.0998, 0., 0., 0.],
                              [-.0996, 0., 0., 0.]]), .05)
    runner._phase, runner._plan_id = "ready", "plan"
    return NS(r=runner, c=connection, h=host, s=state, time=stamp, sent=sent, released=released,
              tmp=tmp_path)


def _complete_measured_plan(rig):
    r = rig.r
    r.tick()
    assert not rig.sent
    r.execute_arm_trajectory("plan")
    r.tick()
    rig.time[0] += .025
    r.tick()
    assert len(rig.sent) == 1
    for _ in range(2):
        rig.time[0] = r._next_at
        rig.c.telemetry_received_at = rig.time[0]
        r.tick()
    assert r.status()["phase"] == "settling"
    rig.h.q = SimQ(-.0996, 0., 0., 0.)
    for _ in range(3):
        rig.time[0] = r._next_at
        rig.c.telemetry_received_at = rig.time[0]
        r.tick()
    assert r.status()["phase"] == "completed"
    assert [q[0] for q, _ in rig.sent] == [-.1, -.0998, -.0996, -.0996, -.0996]
    assert [route for _, route in rig.sent] == [("robot", "boot", "lease")] * 5
    with pytest.raises(RuntimeError, match="unconsumed"):
        r.execute_arm_trajectory("plan")


def test_plan_is_not_motion_and_execute_consumes_once(rig):
    _complete_measured_plan(rig)


def test_final_goal_accepts_stable_feedback_inside_path_tracking_limit(rig):
    r = rig.r
    r.execute_arm_trajectory("plan")
    for _ in range(3):
        rig.time[0] = r._next_at
        rig.c.telemetry_received_at = rig.time[0]
        r.tick()
    assert r._phase == "settling"

    # This residual is larger than the old 1 mm / 0.015 rad completion gate,
    # but remains within the 8 mm / 0.12 rad tracking bound used along the path.
    rig.h.q = SimQ(-.0936, .10, 0., 0.)
    for _ in range(3):
        rig.time[0] = r._next_at
        rig.c.telemetry_received_at = rig.time[0]
        r.tick()
    assert r._phase == "completed"
    np.testing.assert_allclose(r._tracking["goal_error"], [.006, .10, 0., 0.])


def test_settling_requires_three_distinct_measurements_not_three_control_ticks(rig):
    r = rig.r
    r.execute_arm_trajectory("plan")
    for _ in range(3):
        rig.time[0] = r._next_at
        rig.c.telemetry_received_at = rig.time[0]
        r.tick()
    assert r.status()["phase"] == "settling"

    rig.h.q = SimQ(-.0996, 0., 0., 0.)
    # The last two polls reuse one measurement within the 350 ms freshness window.
    for sample, fresh in [(1, True), (1, False), (1, False), (2, True), (3, True)]:
        rig.time[0] = r._next_at
        if fresh:
            rig.c.telemetry_received_at = rig.time[0]
        r.tick()
        expected = "completed" if sample == 3 else "settling"
        assert r.status()["phase"] == expected, (
            f"expected {expected} after {sample}/3 distinct measured samples, "
            f"last received at {rig.c.telemetry_received_at:.3f}, tick {rig.time[0]:.3f}"
        )


def test_execute_tolerates_measured_go2_pose_jitter(rig):
    # Jetson stationary samples show sub-mm / 0.1 degree base pose variation.
    current = np.eye(4)
    angle = np.deg2rad(0.1)
    current[:3, :3] = [[np.cos(angle), -np.sin(angle), 0.],
                       [np.sin(angle), np.cos(angle), 0.],
                       [0., 0., 1.]]
    current[:3, 3] = [0.001, 0., 0.]
    rig.r._context = lambda _host: {"base_world_T": current}

    assert rig.r.execute_arm_trajectory("plan")["phase"] == "executing"
    assert not rig.sent  # Execute acceptance itself does not send a waypoint.


@pytest.mark.parametrize("translation_m,angle_deg", [
    (0.003, 0.0),
    (0.0, 0.5),
])
def test_execute_still_rejects_meaningful_arm_base_motion(rig, translation_m, angle_deg):
    current = np.eye(4)
    angle = np.deg2rad(angle_deg)
    current[:3, :3] = [[np.cos(angle), -np.sin(angle), 0.],
                       [np.sin(angle), np.cos(angle), 0.],
                       [0., 0., 1.]]
    current[0, 3] = translation_m
    rig.r._context = lambda _host: {"base_world_T": current}

    with pytest.raises(RuntimeError, match=r"arm base moved; replan.*translation .*rotation"):
        rig.r.execute_arm_trajectory("plan")
    assert not rig.sent


def test_execution_cancels_if_arm_base_moves_beyond_jitter_window(rig):
    rig.r.execute_arm_trajectory("plan")
    current = np.eye(4)
    current[0, 3] = 0.003
    rig.r._context = lambda _host: {"base_world_T": current}

    rig.r.tick()

    assert rig.r.status()["phase"] == "failed"
    assert "arm base moved; replan" in rig.r.status()["reason"]
    assert "3.00 mm / 2.00 mm" in rig.r.status()["reason"]
    assert not rig.sent
    assert rig.released == [("robot", "boot", "lease")]


@pytest.mark.parametrize("change,reason", [
    (lambda x: setattr(x.h, "torque_enabled", False), "Torque"),
    (lambda x: setattr(x.h, "claw_closed", True), "open claws"),
    (lambda x: setattr(x.h, "q", SimQ(-.11, 0., 0., 0.)), "start moved"),
    (lambda x: setattr(x.c, "telemetry_received_at", 9.), "fresh measured"),
    (lambda x: setattr(x.c, "lease_id", "new-lease"), "route/model/world"),
    (lambda x: x.c.endpoints[0].update(instance_id="new-boot"), "route/model/world"),
    (lambda x: (x.tmp/"world.yml").write_text("cuboid: {}"), "route/model/world"),
    (lambda x: setattr(x.s, "target_x", .1), "XYZ changed"),
    (lambda x: setattr(x.h, "safety_fault", "overcurrent"), "overcurrent"),
])
def test_execution_rechecks_prepared_state_without_sending(rig, change, reason):
    change(rig)
    with pytest.raises(RuntimeError, match=reason):
        rig.r.execute_arm_trajectory("plan")
    assert not rig.sent


def test_go2_arm_planning_requires_measured_go2_pose_and_leg_state(rig):
    rig.r.service._go2_arm_mount = object()
    with pytest.raises(RuntimeError, match="body position and orientation"):
        rig.r._feedback()

    rig.h.go2_base_pos = (0.0, 0.0, 0.4)
    rig.h.go2_base_rpy = (0.0, 0.0, 0.0)
    with pytest.raises(RuntimeError, match="12-joint GO2 state"):
        rig.r._feedback()

    rig.h.go2_leg_q = (0.0,) * 12
    assert rig.r._feedback() is rig.h


def test_go2_stationary_gate_tolerates_imu_bias_but_rejects_motion(rig):
    rig.r.service._go2_arm_mount = object()
    rig.h.go2_base_pos = (0.0, 0.0, 0.4)
    rig.h.go2_base_rpy = (0.0, 0.0, 0.0)
    rig.h.go2_leg_q = (0.0,) * 12
    rig.h.go2_base_lin_vel_body = (1e-7, -2e-7, 1e-7)
    # This is the gyro noise measured while the real GO2 is standing still.
    rig.h.go2_base_ang_vel = (-0.018, 0.021, -0.014)
    assert rig.r._feedback() is rig.h

    rig.h.go2_base_ang_vel = (0.0, 0.0, 0.051)
    with pytest.raises(RuntimeError, match=r"angular speed 0\.0510 rad/s.*limit 0\.0500"):
        rig.r._feedback()

    rig.h.go2_base_ang_vel = (0.0, 0.0, 0.0)
    rig.h.go2_base_lin_vel_body = (0.011, 0.0, 0.0)
    with pytest.raises(RuntimeError, match=r"linear speed 0\.0110 m/s.*limit 0\.0100"):
        rig.r._feedback()


def test_status_reports_current_xyz_while_go2_is_moving(monkeypatch, rig):
    class ReachModel:
        def __init__(self, *, context, limit):
            assert context["base_world_T"] is not None

        def grasp_position(self, q):
            return np.array([0.12, -0.01, 0.50])

    monkeypatch.setattr("elesim_pilot.arm_trajectory._ReachModel", ReachModel)
    rig.r._context = lambda _host: {"base_world_T": np.eye(4), "limit": object()}
    rig.r.service._go2_arm_mount = object()
    rig.h.go2_base_pos = (0.0, 0.0, 0.4)
    rig.h.go2_base_rpy = (0.0, 0.0, 0.0)
    rig.h.go2_leg_q = (0.0,) * 12
    rig.h.go2_base_lin_vel_body = (0.02, 0.0, 0.0)
    rig.h.go2_base_ang_vel = (0.0, 0.0, 0.0)

    status = rig.r.status()

    assert "linear speed 0.0200 m/s" in status["blocked_reason"]
    assert status["can_plan"] is False
    assert status["current_xyz"] == [0.12, -0.01, 0.50]


@pytest.mark.parametrize("change,reason", [
    (lambda x: (x.time.__setitem__(0, 10.4), setattr(x.c, "telemetry_received_at", 10.4)),
     "control loop stalled"),
    (lambda x: setattr(x.h, "q", SimQ(-.11, 0., 0., 0.)), "tracking error"),
    (lambda x: setattr(x.c, "telemetry_received_at", 9.), "fresh measured"),
    (lambda x: setattr(x.h, "torque_enabled", False), "Torque"),
    (lambda x: setattr(x.c, "lease_id", "new"), "boot/lease"),
])
def test_execution_cancels_on_feedback_route_and_deadline_failure(rig, change, reason):
    rig.r.execute_arm_trajectory("plan")
    change(rig)
    rig.r.tick()
    assert rig.r.status()["phase"] == "failed"
    assert reason in rig.r.status()["reason"]
    assert not rig.sent
    assert rig.released == [("robot", "boot", "lease")]


@pytest.mark.parametrize("trip,reason", [
    ("cancel", "Pilot stopping"),
    ("stall", "control deadline"),
    ("torque", "Torque"),
    ("fault", "overcurrent"),
    ("stale", "fresh measured"),
])
@pytest.mark.parametrize("kind", ["curobo", "robot-hug"])
def test_curobo_rechecks_breakers_after_context_before_send(rig, trip, reason, kind):
    if kind == "robot-hug":
        _start_hug_playback(rig)
    else:
        rig.r.execute_arm_trajectory("plan")
        rig.r.tick()
    assert len(rig.sent) == 1
    rig.time[0] = rig.r._next_at
    rig.c.telemetry_received_at = rig.time[0]
    original = rig.r._context

    def interrupted(host):
        rig.r._context = original
        if trip == "cancel":
            rig.r.request_cancel()
        elif trip == "stall":
            rig.time[0] += .26
        elif trip == "torque":
            host.torque_enabled = False
        elif trip == "fault":
            host.safety_fault = "overcurrent"
        else:
            rig.c.telemetry_received_at -= .36
        return original(host)

    rig.r._context = interrupted
    rig.r.tick()
    assert len(rig.sent) == 1
    assert rig.released == [("robot", "boot", "lease")]
    assert rig.r._phase == ("cancelled" if trip == "cancel" else "failed")
    assert reason in rig.r._reason


def test_short_scheduler_delay_rebases_clock_without_skipping_waypoints(rig):
    rig.r.execute_arm_trajectory("plan")
    rig.time[0] += 0.15
    rig.c.telemetry_received_at = rig.time[0]

    rig.r.tick()

    assert rig.r.status()["phase"] == "executing"
    assert rig.r._index == 1
    assert rig.r._next_at == pytest.approx(rig.time[0] + 0.05)
    assert len(rig.sent) == 1
    assert not rig.released


def test_operator_interlock_preserves_stop_without_torque_on(rig):
    rig.r.execute_arm_trajectory("plan")
    for name in ("home_controls", "apply_partial_control_u", "torque_on", "select_endpoint"):
        with pytest.raises(RuntimeError, match="workflow active"):
            rig.r.guard_operator("service_call", name)
    rig.r.guard_operator("view_snapshot", "")
    assert not rig.r.allow_motion({"command": "target", "q": [0]*4})
    # Torque OFF must use the existing lease, not a lease revoked before delivery.
    rig.r.guard_operator("service_call", "torque_off")
    assert not rig.released
    assert rig.r.allow_motion({"command": "torque_off"})
    assert rig.r.status()["phase"] == "cancelled"


def test_motor_recovery_cancels_trajectory_without_releasing_robot_lease(rig):
    rig.r.execute_arm_trajectory("plan")

    rig.r.guard_operator("service_call", "reboot_faulted_motor")

    assert rig.r.status()["phase"] == "cancelled"
    assert rig.released == []


def test_cancel_discards_late_cuda_result(rig):
    rig.r._phase = "planning"
    generation = rig.r._generation
    plan = rig.r._plan
    rig.r.cancel_arm_trajectory()
    rig.r._result = generation, plan
    rig.r.tick()
    assert rig.r.status()["phase"] == "cancelled"
    assert not rig.sent


def test_cancel_terminates_cuda_process_and_unblocks_next_plan(rig):
    class Process:
        exitcode = -15

        def __init__(self):
            self.alive = True
            self.terminated = False

        def is_alive(self):
            return self.alive

        def terminate(self):
            self.terminated = True
            self.alive = False

        def join(self, timeout=None):
            pass

        def close(self):
            pass

    class Channel:
        closed = False

        def close(self):
            self.closed = True

    process, channel = Process(), Channel()
    rig.r._phase = "planning"
    rig.r._cuda_process, rig.r._cuda_connection = process, channel

    status = rig.r.cancel_arm_trajectory()

    assert process.terminated
    assert channel.closed
    assert status["phase"] == "cancelled"
    assert status["can_plan"] is True


def test_cancel_keeps_planning_blocked_if_cuda_process_will_not_exit(rig):
    class StuckProcess:
        exitcode = None

        def is_alive(self):
            return True

        def terminate(self):
            pass

        def kill(self):
            pass

        def join(self, timeout=None):
            pass

    class Channel:
        def close(self):
            pass

    rig.r._phase = "planning"
    rig.r._cuda_process = StuckProcess()
    rig.r._cuda_connection = Channel()

    status = rig.r.cancel_arm_trajectory()

    assert status["can_plan"] is False
    assert "restart Pilot" in status["blocked_reason"]


def test_next_plan_replaces_cuda_process_after_late_termination(monkeypatch, rig):
    class Process:
        exitcode = None

        def __init__(self, alive):
            self.alive = alive

        def is_alive(self):
            return self.alive

        def start(self):
            self.alive = True

        def close(self):
            self.alive = False

    class Channel:
        def close(self):
            pass

    class Context:
        def __init__(self):
            self.created = Process(False)

        def Pipe(self, duplex):
            assert duplex
            return Channel(), Channel()

        def Process(self, **kwargs):
            assert kwargs["target"].__name__ == "_curobo_worker_process"
            return self.created

    old = Process(False)
    rig.r._cuda_process, rig.r._cuda_connection = old, Channel()
    rig.r._cuda_terminating = True
    context = Context()
    monkeypatch.setattr("elesim_pilot.arm_trajectory.multiprocessing.get_context",
                        lambda _name: context)

    process, channel = rig.r._ensure_curobo_process()

    assert process is context.created
    assert process.is_alive()
    assert channel is rig.r._cuda_connection
    assert not rig.r._cuda_terminating


def test_spawned_curobo_worker_reports_errors_and_accepts_shutdown(tmp_path):
    import multiprocessing
    from elesim_pilot.arm_trajectory import _curobo_worker_process

    world = tmp_path / "world.yml"
    world.write_text("{}")
    context = multiprocessing.get_context("spawn")
    parent, child = context.Pipe(duplex=True)
    process = context.Process(
        target=_curobo_worker_process,
        args=(child, str(tmp_path / "missing-model"), str(world)),
        daemon=True,
    )
    process.start()
    child.close()
    try:
        parent.send({
            "type": "plan", "digest": [hashlib.sha256(world.read_bytes()).hexdigest()],
            "expected_bounds": [[-0.2, 0.0], [-1.5, 1.5], [-0.6, 0.6], [-0.6, 0.6]],
            "start": [-0.1, 0.0, 0.0, 0.0],
            "target": [0.0, 0.0, 0.0], "base": np.eye(4).tolist(),
        })
        assert parent.poll(10.)
        assert parent.recv() == {"type": "stage", "stage": "Loading CUDA and collision model"}
        assert parent.poll(10.)
        result = parent.recv()
        assert result["type"] == "result" and not result["ok"]
        assert str(tmp_path / "missing-model" / "metadata.json") in result["error"]
        parent.send({"type": "stop"})
        process.join(5.)
        assert not process.is_alive()
        assert process.exitcode == 0
    finally:
        parent.close()
        if process.is_alive():
            process.terminate()
            process.join(2.)
        process.close()


@pytest.mark.parametrize("prestarted", [False, True])
@pytest.mark.parametrize("failure", [None, "standoff", "endpoint"])
def test_cuda_worker_returns_object_center_goal_and_rejects_partial_approach(
    monkeypatch, tmp_path, failure, prestarted,
):
    from elesim_pilot.arm_trajectory import _curobo_worker_process
    bounds = [[-1., 1.]] * 4
    base = np.eye(4)
    base[:3, :3] = [[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]]
    base[:3, 3] = [.1, .2, .3]
    target = base[:3, :3] @ [.2, 0., 0.] + base[:3, 3]
    checked = []
    loads, warmups = [], []

    class Planner:
        def __init__(self, *_args, **_kwargs):
            self.bounds = np.asarray(bounds)
            loads.append(self)
            self.joint_names = list("abcd")
        def warmup(self):
            warmups.append(self)

        def plan_to_target(self, start, local, **_kwargs):
            np.testing.assert_allclose(_kwargs["direction"], [0., -1., 0.])
            np.testing.assert_allclose(local, [.2, 0., 0.], atol=1e-8)
            goal = [.2, 0., 0., 0.]
            endpoint = [.17, 0., 0., 0.] if failure == "endpoint" else goal
            reported = [.17, 0., 0.] if failure == "standoff" else local
            return goal, NS(positions=[start, endpoint], dt_s=.05), reported

        def validate_path(self, points, *, target_sphere_center):
            checked.append(len(points))
            np.testing.assert_allclose(target_sphere_center, [.2, 0., 0.], atol=1e-8)

        def forward(self, q):
            return {"position": [q[0], 0., 0.]}

    monkeypatch.setattr("elesim_pilot.robot.arm.curobo.CuRoboPlanner", Planner)
    digest = (hashlib.sha256(b"{}").hexdigest(),)
    requests = iter([dict(type="plan", digest=digest, expected_bounds=bounds,
                          start=[0.]*4, target=target.tolist(), target_dir=[1., 0., 0.], base=base.tolist()),
                     dict(type="stop")])
    sent = []
    world = tmp_path / "world.yml"
    world.write_text("{}")
    _curobo_worker_process(NS(recv=lambda: next(requests), send=sent.append), str(tmp_path), str(world),
                           digest if prestarted else None)
    assert len(loads) == 1 and len(warmups) == int(prestarted)
    assert sum(m.get("stage") == "Loading CUDA and collision model" for m in sent) == int(not prestarted)
    result = sent[-1]
    if failure is None:
        assert result["ok"]
        np.testing.assert_allclose(result["goal_xyz"], [.2, 0., 0.], atol=1e-8)
        assert checked == [3]  # the inserted execution sample is checked too
    else:
        assert not result["ok"]
        assert ("object centre" if failure == "standoff" else "between the claws") in result["error"]


def test_cancel_releases_original_route(rig):
    rig.r._started_at, rig.r._finished_at = 7., 9.
    rig.r.execute_arm_trajectory("plan")
    rig.r.tick()
    rig.time[0] += .025
    assert rig.r.status()["execution_elapsed_s"] == pytest.approx(.025)
    assert rig.r.cancel_arm_trajectory()["elapsed_s"] == 2.
    rig.time[0] += .05
    rig.r.tick()
    assert len(rig.sent) == 1
    assert rig.released == [("robot", "boot", "lease")]


def test_preflight_failure_is_published_instead_of_silent_idle(rig):
    rig.c.active_target = ""
    with pytest.raises(RuntimeError, match="Robot is not connected") as error:
        rig.r.plan_arm_to_target()
    status = rig.r.status()
    assert status["phase"] == "failed"
    assert status["reason"] == str(error.value)
    assert "not connected" in status["blocked_reason"]
    assert not status["can_plan"]
    assert not rig.sent


def test_progress_elapsed_time_and_cancel_fence(rig):
    rig.r._phase = "planning"
    rig.r._started_at = rig.time[0]
    generation = rig.r._generation
    rig.r._progress("Solving position IK", generation)
    rig.time[0] += 2
    assert rig.r.status()["stage"] == "Solving position IK"
    assert rig.r.status()["elapsed_s"] == 2
    rig.r.cancel_arm_trajectory()
    rig.time[0] += 10
    rig.r._progress("Old worker completed", generation)
    assert rig.r.status()["stage"] == "cancelled"
    assert rig.r.status()["elapsed_s"] == 2


def test_measured_linear_endpoint_noise_does_not_reject_reachable_plan():
    from elesim_pilot.arm_trajectory import measured_planning_start
    bounds = np.array([[-.142,0],[-np.pi/2,np.pi/2],[-.6284,.6284],[-.6284,.6284]])
    measured = np.array([-.14212454212454212, .00076699, -.5936421, .59272149])
    start = measured_planning_start(measured, bounds)
    assert start[0] == -.142
    assert measured[0] == -.14212454212454212
    np.testing.assert_array_equal(start[1:], measured[1:])
    np.testing.assert_array_equal(measured_planning_start(start, bounds), start)


@pytest.mark.parametrize("axis,value,name", [(0,-.142201,"Linear"), (0,.000201,"Linear"),
                                            (1,np.pi/2+.00101,"Roll"),
                                            (2,-.62941,"Bend1"), (3,.62941,"Bend2")])
def test_real_start_limit_violations_still_fail_with_axis_and_excess(axis,value,name):
    from elesim_pilot.arm_trajectory import measured_planning_start
    bounds = [[-.142,0],[-np.pi/2,np.pi/2],[-.6284,.6284],[-.6284,.6284]]
    q = [-.1,0,0,0]; q[axis] = value
    with pytest.raises(RuntimeError, match=f"Measured start {name}=.*excess"):
        measured_planning_start(q,bounds)


def test_ghost_preview_is_ready_only_bounded_and_keeps_original_timing(rig):
    rig.r._plan = (np.linspace([-.1,0,0,0],[-.05,.2,.1,-.1],4000),.03)
    original = rig.r._plan[0].copy()
    preview = rig.r.preview()
    assert 2 <= len(preview['positions']) <= 96
    assert preview['positions'][0] == original[0].tolist()
    assert preview['positions'][-1] == original[-1].tolist()
    assert preview['times_s'][0] == 0
    assert preview['times_s'][-1] == 3999*.03
    np.testing.assert_array_equal(rig.r._plan[0],original)
    assert not rig.sent
    for phase in ('planning','executing','settling','cancelled','failed','completed'):
        rig.r._phase = phase
        assert rig.r.preview() is None
    rig.r._phase='ready';rig.time[0]=131
    assert rig.r.preview() is None


def test_slow_robot_pauses_path_instead_of_running_commands_ahead(rig):
    rig.r._plan=(np.array([[-.1,0,0,0],[-.098,0,0,0],[-.092,0,0,0]]),.05)
    rig.r.execute_arm_trajectory("plan")
    for _ in range(3):
        rig.time[0]=rig.r._next_at
        rig.c.telemetry_received_at=rig.time[0]
        rig.r.tick()
    assert rig.r._index==2
    assert rig.sent[-1][0][0]==-.098  # repeat last goal, not the distant next sample
    assert rig.r.status()['tracking']['waiting']
    rig.h.q=SimQ(-.093,0,0,0)
    rig.time[0]=rig.r._next_at;rig.c.telemetry_received_at=rig.time[0]
    rig.r.tick()
    assert rig.sent[-1][0][0]==-.092
    assert rig.r._phase=='settling'
    assert not rig.released


def test_stationary_robot_follow_wait_is_bounded_and_releases_lease(rig):
    rig.r._plan=(np.array([[-.1,0,0,0],[-.098,0,0,0],[-.092,0,0,0]]),.05)
    rig.r.execute_arm_trajectory("plan")
    for _ in range(70):
        rig.time[0]=rig.r._next_at;rig.c.telemetry_received_at=rig.time[0]
        rig.r.tick()
        if rig.r._phase=='failed':break
    assert rig.r._phase=='failed'
    assert 'within 3 seconds' in rig.r._reason
    assert rig.released == [("robot", "boot", "lease")]
    assert max(q[0] for q,route in rig.sent)<=-.098


def test_tracking_failure_names_axis_and_values_without_relaxing_limit(rig):
    rig.r.execute_arm_trajectory("plan")
    rig.h.q=SimQ(-.109,0,0,0)
    rig.r.tick()
    assert 'Linear' in rig.r._reason
    assert 'measured=' in rig.r._reason and 'commanded=' in rig.r._reason
    assert rig.r._phase=='failed' and not rig.sent


def test_reconstructed_hug_is_sim_only_and_requires_measured_home(rig):
    from elesim_protocol import SimMappingConfig
    r=rig.r
    path=np.tile([-.12,0.,-.59,.59],(2001,1))
    with pytest.raises(RuntimeError,match='simulation-only'):
        r.prepare_hug_trajectory(path,.01,[.4,.1,.55],lambda:None)
    rig.c.endpoints[0]['role']='sim'
    rig.c.trajectory_telemetry['q_source']='simulated'
    rig.c.mapping=SimMappingConfig()
    with pytest.raises(RuntimeError,match='Home'):
        r.prepare_hug_trajectory(path,.01,[.4,.1,.55],lambda:None)
    assert r._plan_kind == 'curobo'
    rig.h.q=SimQ(*path[0]);rig.s.set_target=lambda *xyz:None
    rig.s.target_x,rig.s.target_y,rig.s.target_z=.4,.1,.55
    valid=[True]
    def validate():
        if not valid[0]:raise RuntimeError('scene changed')
    result=r.prepare_hug_trajectory(path,.01,[.4,.1,.55],validate)
    assert result['phase']=='ready' and not rig.sent
    valid[0]=False
    with pytest.raises(RuntimeError,match='scene changed'):
        r.execute_arm_trajectory(result['plan_id'])
    assert not rig.sent


def test_first_prepare_reconstructed_hug_uses_simulated_feedback(rig, monkeypatch):
    from elesim_pilot.main import _ControlFacade
    from elesim_pilot.reconstruction import hug
    from elesim_pilot.robot.arm.iklib import kinematics
    from elesim_protocol import SimMappingConfig

    rig.c.endpoints[0]['role'] = 'sim'
    rig.c.trajectory_telemetry = {'q_source': 'simulated'}
    rig.c.mapping = SimMappingConfig()
    rig.s.set_target = lambda *coords: None
    path = np.tile([-.12, 0., -.59, .59], (2001, 1))
    rig.h.q = SimQ(*path[0])
    manifest = dict(phase='completed', scene_manifest='scene.json', scene_revision=1,
                    sim_id='robot', sim_boot_id='boot', job_id='one')
    sim = NS(paused=False, epoch=1)
    scan = NS(status=lambda: manifest, route=lambda: ('robot', 'boot', 'lease'),
              _checked_feedback=lambda: (None, np.eye(4), sim), _base=np.eye(4), _epoch=1,
              simulation_status=lambda: sim)
    monkeypatch.setattr(hug, 'extract_target', lambda *_: {'center_world_m': [.45, .11, .5], 'diameter_mm': 100., 'residual_m': 0.})
    model = NS(meta={'dt_s': .01, 'lower': [-1.]*4, 'upper': [1.]*4}, validate_robot=lambda _: None, validate_physics=lambda _: None,
               resolve=lambda _, **kw: (path, {}))
    monkeypatch.setattr(hug, 'HugModel', lambda _: model)
    monkeypatch.setattr(kinematics, '_forward_link_tf', lambda *_: {'node0': (np.zeros(3), np.eye(3))})
    facade = NS(_object_scan=scan, _arm_trajectory=rig.r, _hug_model_root=rig.tmp, _connection=rig.c)
    with pytest.raises(RuntimeError, match='identity/v1'):
        rig.r._feedback()
    result = _ControlFacade.plan_reconstructed_hug(facade)
    assert result['plan_id'] and rig.r._phase == 'ready' and not rig.sent

def test_reconstructed_playback_sends_one_hug_path_and_waits_for_sim(rig):
    from elesim_protocol import SimMappingConfig
    r, connection = rig.r, rig.c
    connection.endpoints[0]['role'] = 'sim'
    connection.mapping = SimMappingConfig()
    connection.trajectory_telemetry['q_source'] = 'simulated'
    wire = []
    connection.send_workflow_motion = lambda payload, route: wire.append(payload['timed_arm'])
    rig.h.q = SimQ(-.12, 0., -.59, .59)
    rig.s.set_target = lambda *xyz: None
    path = np.tile([-.12, 0., -.59, .59], (2001, 1))
    ident = r.prepare_hug_trajectory(path, .01, [0.,0.,0.], lambda: None)['plan_id']
    r.execute_arm_trajectory(ident)
    r.tick()
    assert wire == [dict(id=ident, operation='start_hug', q=path.tolist(), dt_s=.01)]
    connection.trajectory_telemetry['timed_arm'] = dict(id=ident, state='executing', tick=10)
    rig.time[0] += .11
    connection.telemetry_received_at = rig.time[0]
    r.tick()
    assert wire[-1] == dict(id=ident, operation='keepalive')
    connection.trajectory_telemetry['timed_arm'].update(state='completed', tick=2000)
    for _ in range(4):
        rig.time[0] += .01
        connection.telemetry_received_at = rig.time[0]
        r.tick()
    assert r.status()['phase'] == 'completed'
    assert not rig.sent


def test_missing_gripper_requires_selected_robot_capability(rig):
    from elesim_protocol import CAPABILITY_ARM_WITHOUT_CLAW
    rig.h.claw_closed = None
    with pytest.raises(RuntimeError, match="claws"):
        rig.r._feedback()
    rig.c.endpoints[0]["capabilities"] = [CAPABILITY_ARM_WITHOUT_CLAW]
    assert rig.r._feedback() is rig.h
    rig.h.claw_closed = True
    with pytest.raises(RuntimeError, match="claws"):
        rig.r._feedback()


def test_only_successful_path_is_stored_and_revalidated(rig):
    from elesim_protocol import SimMappingConfig
    from elesim_pilot.trajectory_store import TrajectoryStore, validate_replay
    rig.c.mapping = SimMappingConfig()
    runner = rig.r
    runner.store = TrajectoryStore(rig.tmp/"paths")
    with pytest.raises(RuntimeError):
        runner.save_arm_trajectory("before", "plan")
    _complete_measured_plan(rig)
    item = runner.save_arm_trajectory("demo", runner.status()["completion_id"])
    saved = runner.store.load(item["id"])
    assert "lease" not in str(saved)
    with pytest.raises(ValueError):
        runner.store.load("../invalid")
    planner = NS(bounds=np.array([[-1, 1]]*4), metadata={"max_velocity": [1.]*4},
                 forward=lambda q: {"position": [0.]*3}, validate_path=lambda *a, **kw: None)
    result = validate_replay(planner, saved, runner._start, np.zeros(3))
    assert not result["returning"]
    np.testing.assert_allclose(result["positions"][::2], runner._plan[0])
    start = runner._start + .01
    planner.plan_joint = lambda a, b, **kw: NS(positions=[a, b], dt_s=.05)
    result = validate_replay(planner, saved, start, np.zeros(3))
    assert result["returning"]
    np.testing.assert_allclose(result["positions"][-1], runner._start)
    planner.metadata["max_velocity"] = [1e-6]*4
    with pytest.raises(ValueError, match="velocity limits"):
        validate_replay(planner, saved, runner._start, np.zeros(3))
    (rig.tmp/"world.yml").write_text("changed")
    with pytest.raises(RuntimeError, match="mapping differs"):
        runner.load_arm_trajectory(item["id"])
    assert not runner.active and not runner._plan_id
    report = runner.status()
    assert report["phase"] == "failed" and report["stage"] == "saved path preflight failed"
    assert "mapping differs" in report["reason"]
    rig.time[0] += 1.
    assert runner.status()["elapsed_s"] == report["elapsed_s"]
    path = runner.store.directory/(item["id"]+".json")
    path.write_text(path.read_text().replace("demo", "tampered"))
    with pytest.raises(ValueError, match="checksum"):
        runner.load_arm_trajectory(item["id"])
    assert "checksum" in runner.status()["reason"]
    assert not runner.status()["plan_id"]


def test_residual_observer_is_read_only_and_boot_scoped(rig):
    from elesim_pilot.residual_monitor import attach_residual_monitor, ResidualRecorder
    calls = []
    rig.c.telemetry_observer = lambda data, **source: calls.append(source["source_boot_id"])
    rig.c.on_target_changed = None
    service = NS(current_host_state=lambda: rig.h, _ik_context_for_host=lambda host: {})
    log = rig.tmp/"samples.jsonl"
    recorder = ResidualRecorder(log)
    try:
        monitor = attach_residual_monitor(rig.c, service, recorder=recorder)
        rig.c.telemetry_observer({}, source_id="robot", source_boot_id="other")
        assert "exact" in monitor.snapshot()["reason"]
        rig.c.telemetry_observer({}, source_id="robot", source_boot_id="boot")
        assert monitor.snapshot()["source_boot_id"] == "boot"
        rig.c.on_target_changed("")
        assert not monitor.snapshot()["valid"]
    finally:
        recorder.close()
    assert calls == ["other", "boot"] and not rig.sent
    assert len(log.read_text().splitlines()) == 1


def test_fallback_drops_prior_measurements_and_blocks_execution(rig):
    from elesim_pilot.remote_state import RemoteState
    from elesim_protocol import SimMappingConfig
    state = RemoteState(SimMappingConfig())
    state.accept_telemetry(dict(device="robot", claw_closed=False, claw_load_permille=2,
                                go2=dict(position=[1., 2., 3.], rpy=[0.]*3)))
    assert state.snapshot(tx_seq=0).go2_base_pos == (1., 2., 3.)
    state.accept_telemetry(dict(device="robot", go2_pose_source="last_valid",
                                go2_fallback=dict(position=[1., 2., 3.], rpy=[0.]*3)))
    snapshot = state.snapshot(tx_seq=1)
    assert snapshot.go2_base_pos is None and snapshot.claw_closed is None
    rig.c.trajectory_telemetry.update(go2_pose_source="last_valid")
    with pytest.raises(RuntimeError, match="GO2 pose unavailable"):
        rig.r.execute_arm_trajectory("plan")
    assert not rig.sent


def test_residual_requires_aligned_fresh_imus_and_matching_geometry():
    from elesim_pilot.arm_residual import Calibration, ResidualEstimator, calibrate_mounts
    context = dict(n_seg=1, bend_joint_names=["a", "b"], linear_joint_name="linear",
        roll_joint_name="roll", part_pose_root={}, part_rot_root={}, fk_root_link="base",
        terminal_link_name="tip", old_tip_local_offset=[0., 0., 0.],
        grasp_offset_node_local=[.1, 0., 0.], base_world_T=np.eye(4),
        fk_joint_chain=[dict(name=name, parent=parent, child=child, type="revolute",
            axis_parent=[0., 1., 0.], origin_parent=[.1, 0., 0.])
            for name, parent, child in [("a", "base", "middle"), ("b", "middle", "tip")]])
    sensors = {name: dict(received_age_s=.01, quaternion_wxyz=[1., 0., 0., 0.],
                          freshness_verified=True, fresh=True) for name in ("IMU1", "IMU2")}
    payload = dict(q_source="measured", q=[0.]*4, measurement_monotonic_s=1.,
                   imu_reader=dict(connected=True, sensors=sensors))
    raw = calibrate_mounts(payload, context, payload["q"])
    estimator = ResidualEstimator(Calibration.from_dict(raw))
    result = estimator.estimate(payload, context)
    assert result["valid"] and result["nominal_grasp_xyz"] == result["estimated_grasp_xyz"]
    assert not estimator.estimate(payload, dict(context, n_seg=2))["valid"]
    sensors["IMU1"]["received_age_s"] = .5
    assert not estimator.estimate(payload, context)["valid"]


def test_loading_return_then_replay_demands_distinct_execute_ids(rig, monkeypatch):
    from elesim_pilot import arm_trajectory as module
    from elesim_pilot.trajectory_store import TrajectoryStore
    from elesim_protocol import SimMappingConfig, linear_effective_q_bounds
    rig.c.mapping = SimMappingConfig()
    r = rig.r
    r.store = TrajectoryStore(rig.tmp/"paths")
    r._context = lambda host: dict(base_world_T=np.eye(4), limit=NS(
        roll_min_rad=lambda: -1., roll_max_rad=lambda: 1., bend_lim_rad=lambda: 1.))
    rig.s.set_target = lambda *xyz: None
    monkeypatch.setattr(module, "_ReachModel", lambda **kw: NS(
        grasp_position=lambda q: np.zeros(3), error_vec=lambda q, target: np.zeros(3)))
    r.planner_factory = lambda *args, **kw: NS(
        bounds=np.asarray([linear_effective_q_bounds(rig.c.mapping)] + [(-1., 1.)]*3),
        metadata={"max_velocity": [1.]*4},
        validate_path=lambda *args, **kw: None,
        forward=lambda q: {"position": [0.]*3},
        plan_joint=lambda a, b, **kw: NS(positions=[a, b], dt_s=.05))
    item = r.store.save("test", dict(positions=[[-.095, 0., 0., 0.], [-.094, 0., 0., 0.]],
        dt_s=.05, target_local_xyz=[0.]*3, digests=list(r._digest()), mapping=r._mapping_record()))

    def prepare():
        r.load_arm_trajectory(item["id"])
        r._worker.join(timeout=2)
        r.tick()
        assert r._phase == "ready", r._reason
        return r._plan_id

    first = prepare()
    assert first and r.status()["returning_to_start"] and not rig.sent
    rig.h.q = SimQ(-.095, 0., 0., 0.)
    second = prepare()
    assert first != second and not r.status()["returning_to_start"] and not rig.sent
    with pytest.raises(RuntimeError, match="unconsumed"):
        r.execute_arm_trajectory(first)
    r.execute_arm_trajectory(second)
    assert not rig.sent
    r.tick()
    assert len(rig.sent) == 1


def test_direction_change_requires_replan_but_rescaling_does_not(rig):
    from elesim_pilot.arm_trajectory import _target_direction, _plate_direction
    rig.s.target_vx = 0.
    assert _plate_direction(np.eye(4), _target_direction(rig.s)) is None
    rig.s.target_vx = float("nan")
    with pytest.raises(ValueError, match="finite"):
        _target_direction(rig.s)
    rig.s.target_vx = 3.
    rig.r._target_dir = _target_direction(rig.s)
    rig.s.target_vx = -1.
    with pytest.raises(RuntimeError, match="Target dir changed"):
        rig.r.execute_arm_trajectory("plan")
    assert not rig.sent
    rig.s.target_vx = 1.
    rig.r.execute_arm_trajectory("plan")
    assert rig.r._phase == "executing"


@pytest.mark.parametrize("vx,angle", [(2., 90.), (0., None)])
def test_manual_plan_reports_endpoint_direction_without_moving(rig, monkeypatch, vx, angle):
    from elesim_pilot import arm_trajectory as module
    from elesim_protocol import SimMappingConfig, linear_effective_q_bounds
    rig.s.target_vx = vx
    rig.c.mapping = SimMappingConfig()
    r = rig.r
    r._context = lambda host: dict(base_world_T=np.eye(4), limit=NS(
        roll_min_rad=lambda: -1., roll_max_rad=lambda: 1., bend_lim_rad=lambda: 1.))
    monkeypatch.setattr(module, "_ReachModel", lambda **kw: NS(
        grasp_position=lambda q: np.zeros(3), error_vec=lambda q, target: np.zeros(3),
        grasp_direction=lambda q: np.array([0., 0., -1.])))

    def plan(start, local, *, direction, progress):
        if vx:
            np.testing.assert_allclose(direction, [1., 0., 0.])
        else:
            assert direction is None
        return start, NS(positions=[start, start], dt_s=.05), local

    r.planner_factory = lambda *args, **kw: NS(
        bounds=np.asarray([linear_effective_q_bounds(rig.c.mapping)] + [(-1., 1.)]*3),
        validate_path=lambda *args, **kw: None, forward=lambda q: {"position": [0.]*3},
        plan_to_target=plan)
    r.plan_arm_to_target()
    r._worker.join(timeout=2)
    r.tick()
    assert r._phase == "ready", r._reason
    assert r.status()["direction_error_deg"] == angle
    assert not rig.sent
    assert r.cancel_arm_trajectory()["direction_error_deg"] is None


@pytest.mark.parametrize("diameter", [49, 51, 201, 100.5, True])
def test_manual_hug_rejects_invalid_diameter_before_motion(rig, diameter):
    from elesim_pilot.reconstruction.hug import start_manual_hug
    with pytest.raises(ValueError, match="diameter"):
        start_manual_hug(rig.r, None, None, [0., 0., 0.], diameter)
    assert not rig.sent


def _underslung_hug_model(rig, models):
    """Keep exercising the pinned legacy policy against its original URDFs."""
    from pathlib import Path
    fixture = Path(__file__).parent / "fixtures/hug_underslung"
    root = rig.r.world_path.parent / "legacy"
    plan = root / "planning/zed-mini"
    assembly = root / "assemblies/zed-mini"
    plan.mkdir(parents=True, exist_ok=True)
    assembly.mkdir(parents=True, exist_ok=True)
    for name in ("arm.urdf", "metadata.json", "robot.yml"):
        shutil.copyfile(fixture / name, plan / name)
    shutil.copyfile(fixture / "assembly.urdf", assembly / "arm.urdf")
    shutil.copytree(models / "assemblies/zed-mini/assets", assembly / "assets", dirs_exist_ok=True)
    return plan


@pytest.mark.skipif(not shutil.which("node"), reason="Node solver unavailable")
@pytest.mark.parametrize("diameter", range(50, 201, 5))
def test_manual_hug_starts_bundled_sim_policy_without_scan_or_execute(rig, diameter):
    import csv
    import json
    from pathlib import Path
    from elesim_pilot.reconstruction.hug import start_manual_hug
    from elesim_pilot.robot.arm.iklib.kinematics import _forward_link_tf
    from elesim_protocol import SimMappingConfig
    from workbench.tests.system.smoke_arm_trajectory import context

    root = Path(__file__).resolve().parents[4]
    models = root / "payload/data/models"
    policy = root / "payload/data/policies/hug-d100"
    meta = json.loads((policy / "manifest.json").read_text())
    with (root / "workbench/evidence/curated/hug_stationary_examples_20261216.csv").open() as stream:
        row = next(v for v in csv.DictReader(stream) if int(v["diameter_mm"]) == diameter)
    ctx = context()
    origin, rotation = _forward_link_tf(ctx, [0.]*4)["node0"]
    # The D100 CSV rounds a triangle vertex. Use a point inside the triangle
    # that can be entered at the Manual panel's 0.1 mm precision.
    local = ([.1145, .1562, 0.] if diameter == 100 else
             [round(float(row["node0_local_x_mm"])/1000, 4),
              round(float(row["node0_local_y_mm"])/1000, 4), 0.])
    target = (origin + rotation @ local).tolist()
    rig.s.target_x, rig.s.target_y, rig.s.target_z = target
    rig.s.set_target = lambda *args: None
    rig.h.q = SimQ(*meta["home"])
    rig.c.endpoints[0]["role"] = "sim"
    rig.c.mapping = SimMappingConfig()
    rig.c.trajectory_telemetry = dict(q_source="simulated",
        physics_profile=dict(meta["required_physics"], mirroring=False))
    rig.c.send_workflow_motion = lambda payload, route: rig.sent.append(payload["timed_arm"])
    rig.r._phase = "idle"
    rig.r.model_dir = _underslung_hug_model(rig, models)
    rig.r.world_path = None
    rig.r._context = lambda host: ctx
    sim = NS(paused=False, epoch=1)
    scan = NS(route=lambda: rig.r.route(plan_kind="reconstructed-hug"),
              _checked_feedback=lambda: (None, np.eye(4), sim), simulation_status=lambda: sim)
    result = start_manual_hug(rig.r, scan, policy, target, diameter)
    assert rig.r.status()["phase"] == "executing"
    assert rig.r.status()["hug_diameter_mm"] == diameter
    rig.r.tick()
    assert rig.sent[0]["operation"] == "start_hug"
    assert rig.sent[0]["id"] == result["plan_id"]
    assert len(rig.sent[0]["q"]) == 2001
    sim.epoch += 1
    rig.r.tick()
    assert rig.r.status()["phase"] == "failed"
    assert rig.released and len(rig.sent) == 1


def _robot_hug_fixture(rig):
    import json
    from pathlib import Path
    from elesim_protocol import CAPABILITY_ARM_WITHOUT_CLAW, SimMappingConfig
    from workbench.tests.system.smoke_arm_trajectory import context

    data = Path(__file__).resolve().parents[4] / "payload/data"
    policy = data / "policies/hug-d100"
    home = json.loads((policy / "manifest.json").read_text())["home"]
    body = np.eye(4)
    body[:3, 3] = [.315, 0., .087]
    ctx = context()
    ctx["base_world_T"] = body.copy()
    ctx["base_world_T"][2, 3] += .32
    rig.r.model_dir = _underslung_hug_model(rig, data / "models")

    # Exercise the mounted model on CPU when the isolated CUDA process is absent.
    class OfflineValidator:
        def __init__(self, model_dir, *, world, body_from_plate):
            from workbench.research.debug.mounted_hug_collision import MountedGeometry
            np.testing.assert_allclose(body_from_plate, body)
            assert not world
            self.geometry = MountedGeometry(model_dir)
            self.bounds = self.geometry.original.bounds

        def set_base(self, base):
            np.testing.assert_allclose(base, ctx["base_world_T"])

        def validate_hug_path(self, path, *, start, max_step):
            from elesim_pilot.robot.arm.curobo import hug_entry_samples
            from workbench.research.debug.mounted_hug_collision import batch_contacts
            assert path.shape == (2001, 4)
            rig.validated = path.copy()
            rig.entry = hug_entry_samples(start, path[0], max_step)
            poses = np.unique(np.vstack((rig.entry, path)), axis=0)
            broad = self.geometry.claw_envelope(0., .02)
            candidates = poses[batch_contacts(broad, poses)]
            if candidates.size:
                for i in range(8):
                    part = self.geometry.claw_envelope(.0025*i, .0025*(i+1))
                    if batch_contacts(part, candidates).any():
                        raise RuntimeError("mounted Hug collision")

    rig.r.planner_factory = OfflineValidator
    rig.r._context = lambda _: ctx
    rig.r.service._go2_arm_mount = NS(arm_base_world_transform=lambda *_: body)
    rig.r._phase = "idle"
    rig.c.mapping = SimMappingConfig()
    rig.c.endpoints[0]["capabilities"] = [CAPABILITY_ARM_WITHOUT_CLAW]
    rig.c.trajectory_telemetry.update(q_source="measured", go2_pose_source="measured",
                                      measurement_time_s=10., lease_active=True, hardware_read_failures=0)
    rig.h.q = SimQ(*home)
    rig.h.claw_closed = None
    rig.h.go2_leg_q = [0.] * 12
    rig.h.go2_base_pos = [0., 0., .32]
    rig.h.go2_base_rpy = rig.h.go2_base_lin_vel_body = rig.h.go2_base_ang_vel = [0.] * 3
    rig.h.go2_base_timestamp_s = 10.
    rig.s.controls_locked = False
    target = [.4703, .1391, .55]
    rig.s.target_x, rig.s.target_y, rig.s.target_z = target
    return policy, target


def _servo_sim_hug_fixture(rig):
    import json
    from elesim_protocol.arm_speed import PhysicalArmLimits, physical_joint_rates

    policy, _ = _robot_hug_fixture(rig)
    profile = json.loads((policy / "manifest.json").read_text())["required_physics"]
    limits = PhysicalArmLimits()
    profile.update(
        arm_transmission="equal_angle_2x5_v1", bend_armature=.01,
        command_slew_per_s=[.05, 1., .3, .3],
        gains=dict(model="xm540_mode5_12v_v1", profile="normal", automatic_goal="step_ticks_v1",
                   motors=["XM540-W150", "XM540-W150", "XM540-W270", "XM540-W150"],
                   position_pid=[[1200, 0, 0], [1200, 0, 0], [1200, 0, 4], [1200, 0, 2]],
                   current_raw=[1635]*4, velocity_raw=list(limits.arm_velocity),
                   acceleration_raw=list(limits.arm_acceleration),
                   max_rates=list(physical_joint_rates(limits, rig.c.mapping)),
                   claw=[2000., 0., 200., 100.]))
    encoded = json.dumps(profile, sort_keys=True, separators=(",", ":")).encode()
    profile.update(sha256=hashlib.sha256(encoded).hexdigest(), mirroring=False)
    rig.c.trajectory_telemetry.update(q_source="simulated", physics_profile=profile)
    rig.c.endpoints[0].update(role="sim", capabilities=[])
    rig.c.send_workflow_motion = lambda payload, route: rig.sent.append(payload["timed_arm"])
    rig.h.claw_closed = False
    rig.s.set_target = lambda *args: None
    sim = NS(paused=False, epoch=1)
    base = rig.r._context(rig.h)["base_world_T"].copy()
    scan = NS(route=lambda: rig.r.route(plan_kind="reconstructed-hug"),
              _checked_feedback=lambda: (None, base, sim), simulation_status=lambda: sim)
    return policy, scan, profile


@pytest.mark.skipif(not shutil.which("node"), reason="Node solver unavailable")
def test_manual_sim_servo_hug_dispatches_exact_robot_path_and_fences_changes(rig):
    from elesim_pilot.reconstruction.hug import start_manual_hug
    from elesim_pilot.robot_hug import HugModel, bind_robot_d100, robot_d100_commands

    policy, scan, profile = _servo_sim_hug_fixture(rig)
    model = HugModel(policy)
    # The approval applies only to the stationary servo command, never to
    # arbitrary interpolation or the mobile application's original policy.
    with pytest.raises(ValueError, match="physics differ"):
        model.validate_physics(profile)
    rig.s.target_x, rig.s.target_y, rig.s.target_z = .407, .102, .55
    result = start_manual_hug(rig.r, scan, policy, [.407, .102, .55], 100)
    assert result["plan_id"] and result["diameter_mm"] == 100
    assert rig.r.status()["phase"] == "planning" and not rig.sent
    rig.r._worker.join(timeout=10)
    assert not rig.r._worker.is_alive() and not rig.sent
    # Preparation may outlast the feedback window. DDS kept receiving samples.
    rig.time[0] = rig.c.telemetry_received_at = 10.5
    rig.r.tick()
    assert rig.r._phase == "executing" and len(rig.sent) == 1, rig.r._reason
    upload = rig.sent[0]
    assert upload["id"] == result["plan_id"]
    assert upload["operation"] == "start_hug" and upload["dt_s"] == .01
    path = np.asarray(upload["q"], dtype="<f8")
    assert path.shape == (2001, 4)
    bind_robot_d100(model)
    row = model.capture_solution([-102., 195.5], 1.)
    assert row["point"] == 179
    np.testing.assert_array_equal(path, robot_d100_commands(model, row))
    assert hashlib.sha256(path.tobytes()).hexdigest() == (
        "099369def7a13032a3fdad66863df4e9efc80f7ccd0f02f9edab593a7913f480")
    # Keeping the previous digest cannot conceal a mode change.
    profile["gains"]["automatic_goal"] = "profile"
    rig.r.tick()
    assert rig.r.status()["phase"] == "failed"
    assert rig.released and len(rig.sent) == 1


@pytest.mark.parametrize(("target", "diameter"), [
    ([.407, .102, .55], 180),
    ([.407, .102, .2], 100),
])
def test_manual_sim_servo_hug_rejects_other_cylinders_before_planning(rig, target, diameter):
    from elesim_pilot.reconstruction.hug import start_manual_hug

    policy, scan, _ = _servo_sim_hug_fixture(rig)
    rig.s.target_x, rig.s.target_y, rig.s.target_z = target
    with pytest.raises(ValueError, match="upright D100"):
        start_manual_hug(rig.r, scan, policy, target, diameter)
    assert not rig.sent and rig.r._phase == "idle" and rig.r._worker is None


def test_only_matching_executing_sim_hug_uses_local_stand_window(rig):
    _servo_sim_hug_fixture(rig)
    r = rig.r
    r._plan_kind, r._phase, r._plan_id = "reconstructed-hug", "executing", "a"
    rig.h.go2_base_ang_vel = [0., .07, 0.]
    report = dict(id="a", state="executing", stand_rms_50ms=[.0, .04])
    rig.c.trajectory_telemetry["timed_arm"] = report
    r._timed_hug_sent = False
    with pytest.raises(RuntimeError, match="stationary limit"):
        r._feedback()
    r._timed_hug_sent = True
    assert r._feedback() is rig.h
    for changes in (dict(id="other"), dict(state="completed"), dict(stand_rms_50ms=[0., .051])):
        rig.c.trajectory_telemetry["timed_arm"] = dict(report, **changes)
        with pytest.raises(RuntimeError, match="stationary limit"):
            r._feedback()


@pytest.mark.parametrize("condition", ["match", "short", "failed", "plan", "tick", "boot", "missing"])
def test_sim_hold_requires_matching_terminal_evidence(rig, condition):
    _servo_sim_hug_fixture(rig)
    r = rig.r
    r._plan_kind = "reconstructed-hug"
    r._route = r.route()
    r._phase, r._completed_sim_hug_id, r._index = "completed", "a", 2000
    raw = rig.c.trajectory_telemetry
    raw["timed_arm"] = dict(state="completed", id="a", tick=2000)
    raw["manipulation_evaluation"] = dict(
        id="b" if condition == "plan" else "a", tick=1999 if condition == "tick" else 2000,
        success=condition != "failed", hold_s=4.99 if condition == "short" else 5.)
    if condition == "boot":
        rig.c.endpoints[0]["instance_id"] = "new-boot"
    if condition == "missing":
        del raw["manipulation_evaluation"]
    if condition in ("match", "short", "failed"):
        assert r.status()["sim_hold"]["success"] == (condition == "match")
    else:
        assert "sim_hold" not in r.status()


def test_manual_sim_servo_hug_rejects_tilt_before_planning(rig):
    from elesim_pilot.reconstruction.hug import start_manual_hug

    policy, scan, _ = _servo_sim_hug_fixture(rig)
    target = [.407, .102, .55]
    rig.s.target_x, rig.s.target_y, rig.s.target_z = target
    angle = np.deg2rad(2.)
    base = rig.r._context(rig.h)["base_world_T"]
    base[:3, :3] = [[1., 0., 0.], [0., np.cos(angle), -np.sin(angle)],
                    [0., np.sin(angle), np.cos(angle)]]
    scan._checked_feedback()[1][:] = base
    with pytest.raises(RuntimeError, match="base tilt"):
        start_manual_hug(rig.r, scan, policy, target, 100)
    assert not rig.sent and rig.r._phase == "idle" and rig.r._worker is None


@pytest.mark.skipif(not shutil.which("node"), reason="Node solver unavailable")
def test_manual_sim_servo_hug_wrong_capture_fails_without_sending(rig):
    from elesim_pilot.reconstruction.hug import start_manual_hug

    policy, scan, _ = _servo_sim_hug_fixture(rig)
    target = [.514, .1001, .55]
    rig.s.target_x, rig.s.target_y, rig.s.target_z = target
    start_manual_hug(rig.r, scan, policy, target, 100)
    assert rig.r._phase == "planning" and not rig.sent
    rig.r._worker.join(timeout=10)
    rig.r.tick()
    assert not rig.sent and rig.r._phase == "failed"
    assert "capture point 179" in rig.r._reason


@pytest.mark.parametrize("change", [
    "target", "source", "stale", "boot", "lease", "epoch", "profile", "home", "cancel",
])
def test_manual_sim_servo_hug_rechecks_before_automatic_start(rig, monkeypatch, change):
    from threading import Event
    from elesim_pilot.reconstruction.hug import HugModel, start_manual_hug

    policy, scan, profile = _servo_sim_hug_fixture(rig)
    target = [.407, .102, .55]
    rig.s.target_x, rig.s.target_y, rig.s.target_z = target
    solving, release = Event(), Event()

    def delayed_solver(self, payload, body):
        solving.set()
        assert release.wait(timeout=5)
        return None  # No collision at the original target.

    monkeypatch.setattr(HugModel, "_kernel", delayed_solver)
    start_manual_hug(rig.r, scan, policy, target, 100)
    worker = rig.r._worker
    try:
        assert solving.wait(timeout=5)
        rig.r.tick()
        assert rig.r.status()["phase"] == "planning" and not rig.sent
        if change == "target":
            rig.s.target_x += .01
        elif change == "source":
            rig.c.trajectory_telemetry["q_source"] = "measured"
        elif change == "stale":
            rig.time[0] += .351
        elif change == "boot":
            rig.c.endpoints[0]["instance_id"] = "new-boot"
        elif change == "lease":
            rig.c.lease_id = "new-lease"
        elif change == "epoch":
            scan.simulation_status().epoch += 1
        elif change == "profile":
            profile["gains"]["profile"] = "compliant"
        elif change == "home":
            rig.h.q = SimQ(-.10, 0., 0., 0.)
        else:
            generation = rig.r._generation
            rig.r.cancel_arm_trajectory()
            assert rig.r._generation != generation
    finally:
        release.set()
        worker.join(timeout=10)
    assert not worker.is_alive()
    rig.r.tick()
    assert not rig.sent
    assert rig.r._phase == ("cancelled" if change == "cancel" else "failed"), rig.r._reason
    if change == "stale":
        assert "fresh measured" in rig.r._reason


def test_stationary_sim_servo_hug_preparation_still_requires_execute(rig, monkeypatch):
    from elesim_pilot.reconstruction.hug import HugModel, prepare_stationary_hug

    policy, scan, _ = _servo_sim_hug_fixture(rig)
    target = [.407, .102, .55]
    rig.s.target_x, rig.s.target_y, rig.s.target_z = target
    monkeypatch.setattr(HugModel, "_kernel", lambda *_: None)
    prepared = prepare_stationary_hug(
        rig.r, policy, scan._checked_feedback()[1],
        dict(center_world_m=target, diameter_mm=100, residual_m=0.), lambda: None)
    rig.r.tick()
    assert rig.r._phase == "ready" and not rig.sent and rig.r._worker is None
    assert prepared["point"] == 179 and prepared["plan_id"] == rig.r._plan_id
    assert prepared["execution_sha256"] == hashlib.sha256(
        rig.r._plan[0].astype("<f8").tobytes()).hexdigest()


@pytest.mark.parametrize(("key", "value"), [
    ("mirroring", True), ("dt_s", .0025), ("arm_transmission", "independent"),
    ("model_sha256", "a"*64), ("command_slew_per_s", [.05, 1., .28, .28]),
    ("automatic_goal", "profile"), ("profile", "compliant"), ("current_raw", [1486]*4),
])
def test_manual_sim_servo_hug_rejects_unverified_physics_before_dispatch(rig, key, value):
    import json
    from elesim_pilot.reconstruction.hug import start_manual_hug

    policy, scan, profile = _servo_sim_hug_fixture(rig)
    parameters = profile["gains"] if key in profile["gains"] else profile
    parameters[key] = value
    # Even a self-consistent descriptor from a different Sim must be refused.
    data = {k: v for k, v in profile.items() if k not in ("mirroring", "sha256")}
    encoded = json.dumps(data, sort_keys=True, separators=(",", ":")).encode()
    profile["sha256"] = hashlib.sha256(encoded).hexdigest()
    rig.s.target_x, rig.s.target_y, rig.s.target_z = .407, .102, .55
    with pytest.raises(ValueError, match="physics differ|source-matched"):
        start_manual_hug(rig.r, scan, policy, [.407, .102, .55], 100)
    assert not rig.sent and rig.r._phase == "idle"


@pytest.mark.skipif(not shutil.which("node"), reason="Node solver unavailable")
def test_robot_hug_offline_checked_path_requires_execute_and_measured_feedback(rig):
    from elesim_pilot.reconstruction.hug import start_manual_hug

    policy, target = _robot_hug_fixture(rig)
    r = rig.r
    rig.h.torque_enabled = False
    start_manual_hug(r, None, policy, target, 180, robot_plan=True)
    r._worker.join(timeout=50)
    r.tick()
    assert r._phase == "ready", r._reason
    assert r.preview() and not rig.sent
    assert r._plan[0].shape == (2001, 4)
    with pytest.raises(RuntimeError, match="Confirm"):
        r.execute_arm_trajectory(r._plan_id)
    with pytest.raises(RuntimeError, match="Confirm"):
        r.execute_arm_trajectory(r._plan_id, 175)
    with pytest.raises(RuntimeError, match="Torque"):
        r.execute_arm_trajectory(r._plan_id, 180)
    rig.h.torque_enabled = True
    with pytest.raises(RuntimeError, match="matching"):
        r.execute_arm_trajectory("stale")
    rig.c.lease_id = "different"
    with pytest.raises(RuntimeError, match="route"):
        r.execute_arm_trajectory(r._plan_id, 180)
    rig.c.lease_id = "lease"
    assert not rig.sent
    r.execute_arm_trajectory(r._plan_id, 180)
    r.tick()
    assert len(rig.sent) == 1 and rig.sent[0][1] == ("robot", "boot", "lease")
    rig.c.trajectory_telemetry["q_source"] = "simulated"
    r.tick()
    assert len(rig.sent) == 1 and rig.released == [("robot", "boot", "lease")]
    assert r._phase == "failed"


@pytest.mark.parametrize("bad", ["simulation", "fallback", "stale", "moving", "fault", "locked", "boot", "target"])
def test_robot_hug_fails_closed_without_dispatch(rig, bad):
    from elesim_pilot.reconstruction.hug import start_manual_hug
    policy, target = _robot_hug_fixture(rig)
    if bad == "simulation":
        rig.c.trajectory_telemetry["q_source"] = "simulated"
    if bad == "fallback":
        rig.c.trajectory_telemetry["go2_pose_source"] = "last_valid"
    if bad == "stale":
        rig.h.go2_base_timestamp_s = 9.
    if bad == "moving":
        rig.h.go2_base_lin_vel_body = [.02, 0., 0.]
    if bad == "fault":
        rig.h.safety_fault = "fault"
    if bad == "locked":
        rig.s.controls_locked = True
    if bad == "boot":
        rig.c.endpoints[0]["instance_id"] = ""
    if bad == "target":
        rig.s.target_x += .01
    with pytest.raises(RuntimeError):
        start_manual_hug(rig.r, None, policy, target, 180, robot_plan=True)
    assert not rig.sent and rig.r._worker is None


@pytest.mark.skipif(not shutil.which("node"), reason="Node solver unavailable")
def test_robot_hug_rejects_unsafe_d100_before_ready(rig, monkeypatch):
    from elesim_pilot.reconstruction.hug import start_manual_hug
    from elesim_pilot import robot_hug
    # The original uncorrected reference must still fail mounted validation.
    monkeypatch.setattr(robot_hug, "robot_d100_commands", lambda model, row: model.commands(row))
    policy, _ = _robot_hug_fixture(rig)
    rig.s.target_x, rig.s.target_y = .407, .102
    start_manual_hug(rig.r, None, policy, [.407, .102, .55], 100, robot_plan=True)
    rig.r._worker.join(timeout=50)
    rig.r.tick()
    assert rig.r._phase == "failed" and "mounted Hug collision" in rig.r._reason
    assert not rig.sent and not rig.r._plan_id


def test_d100_profiles_bound_to_the_replayed_commands(rig):
    from elesim_pilot.robot_hug import HugModel, bind_robot_d100, robot_d100_commands
    policy, _ = _robot_hug_fixture(rig)
    model = HugModel(policy)
    old = {r["point"]: r for r in model.capture.rows}
    bind_robot_d100(model)
    assert len(model.capture.rows) == 68
    for row in model.capture.rows:
        reference = robot_d100_commands(model, row, apply_closure=False)
        assert (reference[:, 2] + .5*reference[:, 3]).min() >= -.56000001
        assert hashlib.sha256(reference.astype("<f4").tobytes()).hexdigest() == row["servo_sha256"]
        q = robot_d100_commands(model, row)
        if row["point"] != 179:
            np.testing.assert_array_equal(q, reference)
        assert np.all(np.asarray(row["radii_mm"]) <= old[row["point"]]["radii_mm"])
        assert np.all(abs(np.diff(q,axis=0)) <= np.array(model.meta["max_step"])+1e-7)
        np.testing.assert_allclose(q[:, :2], model.commands(row)[:, :2], atol=1e-7)
    with pytest.raises(ValueError, match="targets differ"):
        robot_d100_commands(model, dict(row, servo_sha256="wrong"))
    assert len(HugModel(policy).capture.rows) == len(old)


def test_d100_179_preload_matches_replayed_bend2_stroke(rig, monkeypatch):
    from elesim_pilot import robot_hug

    policy, _ = _robot_hug_fixture(rig)
    model = robot_hug.HugModel(policy)
    unbound = next(row for row in model.capture.rows if row["point"] == 179)
    original = model.commands(unbound)
    robot_hug.bind_robot_d100(model)
    row = next(row for row in model.capture.rows if row["point"] == 179)
    reference = robot_hug.robot_d100_commands(model, row, apply_closure=False)
    path = robot_hug.robot_d100_commands(model, row)
    np.testing.assert_array_equal(model.commands(row), original)
    np.testing.assert_array_equal(robot_hug.robot_d100_commands(model, unbound), reference)
    np.testing.assert_array_equal(robot_hug.robot_d100_commands(model, row), path)
    np.testing.assert_array_equal(path[:, :3], reference[:, :3])
    np.testing.assert_array_equal(path[:1125], reference[:1125])
    np.testing.assert_array_equal(path[1460:], reference[1460:])
    # Each of five coupled hinges carries a fifth of the shaft angle.
    ticks = (reference[:, 3] - path[:, 3]) * (5 * 4095 / (2 * np.pi))
    np.testing.assert_allclose(ticks[[1124, 1158, 1426, 1460]], [0, 20, 20, 0])
    np.testing.assert_allclose(ticks[1192:1393], 40.)
    assert (np.diff(ticks[1124:1193]) > 0).all()
    assert (np.diff(ticks[1392:1461]) < 0).all()
    with pytest.raises(ValueError, match="tested Robot profile"):
        robot_hug.robot_d100_commands(model, dict(row, servo_sha256="wrong"))
    monkeypatch.setattr(robot_hug, "ROBOT_D100_179_CLOSURE_SHA256", "wrong")
    with pytest.raises(ValueError, match="tested closure profile"):
        robot_hug.robot_d100_commands(model, row)


@pytest.mark.skipif(not shutil.which("node"), reason="Node solver unavailable")
def test_d100_servo_path_requires_separate_execute(rig, monkeypatch):
    from elesim_pilot.arm_trajectory import q_values
    monkeypatch.setattr("elesim_pilot.robot_hug.HugCollision",
                        lambda *_: pytest.fail("fixed Hug constructed the legacy checker"))
    from elesim_pilot.reconstruction.hug import start_manual_hug
    policy, _ = _robot_hug_fixture(rig)
    rig.s.target_x, rig.s.target_y = .407, .102
    r = rig.r
    measured = q_values(rig.h.q) + [.0008, .04, .003, -.005]
    rig.h.q = SimQ(*measured)
    start_manual_hug(r, None, policy, [.407, .102, .55], 100, robot_plan=True)
    r._worker.join(timeout=60)
    r.tick()
    assert r._phase == "ready" and not rig.sent, r._reason
    np.testing.assert_array_equal(rig.entry[0], measured)
    assert len(rig.entry) > 1
    assert r._robot_hug.point == 179
    # The path certified before execution must be the corrected Genesis trial.
    assert hashlib.sha256(rig.validated.astype("<f8").tobytes()).hexdigest() == (
        "099369def7a13032a3fdad66863df4e9efc80f7ccd0f02f9edab593a7913f480")
    np.testing.assert_array_equal(rig.validated, r._plan[0])
    assert r._robot_hug.guard is None
    assert "D100 servo" in r._stage
    r.execute_arm_trajectory(r._plan_id, 100)
    for _ in range(2100):
        rig.time[0] = r._next_at
        if rig.sent:
            rig.h.q = SimQ(*rig.sent[-1][0])
        rig.c.telemetry_received_at = rig.time[0]
        rig.c.trajectory_telemetry["measurement_time_s"] = rig.time[0]
        rig.h.go2_base_timestamp_s = rig.time[0]
        r.tick()
        if not r.active:
            break
    assert r._phase == "completed", r._reason
    np.testing.assert_allclose([q for q, _ in rig.sent[:2001]], r._plan[0])


@pytest.mark.skipif(not shutil.which("node"), reason="Node solver unavailable")
def test_robot_hug_synthetic_following_no_hardware(rig):
    from elesim_pilot.reconstruction.hug import start_manual_hug

    policy, target = _robot_hug_fixture(rig)
    r = rig.r
    start_manual_hug(r, None, policy, target, 180, robot_plan=True)
    r._worker.join(timeout=50)
    r.tick()
    assert r._phase == "ready", r._reason
    r.execute_arm_trajectory(r._plan_id, 180)
    for step in range(2100):
        rig.time[0] = r._next_at
        if step % 10 == 0 and rig.sent:
            rig.h.q = SimQ(*rig.sent[-1][0])
            rig.c.telemetry_received_at = rig.time[0]
            rig.c.trajectory_telemetry["measurement_time_s"] = rig.time[0]
            rig.h.go2_base_timestamp_s = rig.time[0]
        r.tick()
        if not r.active:
            break
    assert r._phase == "completed", r._reason
    assert not rig.released and not r._completion_id
    assert all(route == r._route for _, route in rig.sent)
    np.testing.assert_allclose([q for q, _ in rig.sent[:2001]], r._plan[0])


@pytest.mark.skipif(not shutil.which("node"), reason="Node solver unavailable")
def test_robot_hug_d80_mesh_plan_without_dispatch(rig):
    from elesim_pilot.reconstruction.hug import start_manual_hug

    policy, _ = _robot_hug_fixture(rig)
    target = [.4786, .0908, .55]
    rig.s.target_x, rig.s.target_y, rig.s.target_z = target
    start_manual_hug(rig.r, None, policy, target, 80, robot_plan=True)
    rig.r._worker.join(timeout=75)
    rig.r.tick()
    assert rig.r._phase == "ready", rig.r._reason
    assert rig.r._plan[0].shape == (2001, 4)
    assert not rig.sent


def test_hug_mesh_rechecks_only_unresolved_pairs_and_rejects_timeout(rig):
    from elesim_pilot.reconstruction.hug import HugModel
    from elesim_pilot.robot_hug import HugCollision
    from elesim_pilot.robot.arm.manual_collision import ArmClearanceViolation

    policy, _ = _robot_hug_fixture(rig)
    model = HugModel(policy)
    guard = HugCollision(rig.r.model_dir)
    arm = guard.geometry.arm
    q = np.clip(model.paths[0, 910], *guard.bounds.T)
    pair = arm.pairs.index(("housing", "gripper_claw_right"))
    assert arm.pair_clearances(q)[pair] < 0
    # The meshes are separated at this one pose even over the claw stroke.
    guard.mesh.require(q, np.zeros(4), [pair], float("inf"))
    with pytest.raises(ArmClearanceViolation):
        guard.mesh.require(q, np.zeros(4), [pair], 0.)
    with pytest.raises(ArmClearanceViolation):
        guard.mesh.require(np.clip(model.paths[1, 820], *guard.bounds.T), np.zeros(4), [pair], float("inf"))


def test_robot_hug_pose_limits_and_capture_binding():
    from scipy.spatial.transform import Rotation
    from elesim_pilot.robot_hug import RobotHug, require_frame

    hug = RobotHug.__new__(RobotHug)
    hug.demo = False
    hug.base = np.eye(4)
    hug.target = np.array([.2, 0., .15])
    hug.node_from_base = np.eye(3)
    hug.solver_xy = np.array([0., 0.])
    hug.diameter, hug.point = 80, 1
    table = NS(select=lambda xy, reserve, *, planned_point: {"point": planned_point})
    hug.model = NS(table_for=lambda diameter: table)
    base = np.eye(4)
    for mm in (1.78, 20.):
        base[0, 3] = mm / 1000
        hug.validate(base)
    base[0, 3] = .02001
    with pytest.raises(RuntimeError, match="base moved"):
        hug.validate(base)
    base = np.eye(4)
    for deg in (.69, 1.):
        base[:3, :3] = Rotation.from_euler("y", deg, degrees=True).as_matrix()
        hug.validate(base)
    base[:3, :3] = Rotation.from_euler("y", 1.01, degrees=True).as_matrix()
    with pytest.raises(RuntimeError, match="tilt"):
        require_frame(base)
    base[:3, :3] = Rotation.from_euler("z", 1.01, degrees=True).as_matrix()
    with pytest.raises(RuntimeError, match="base moved"):
        hug.validate(base)
    base[:3, :3] = Rotation.from_euler("z", 1., degrees=True).as_matrix()
    base[1, 3] = .019
    with pytest.raises(RuntimeError, match="target drift"):
        hug.validate(base)
    table.select = lambda xy, reserve, *, planned_point: {"point": 9}
    with pytest.raises(RuntimeError, match="capture region"):
        hug.validate(np.eye(4))


@pytest.mark.skipif(not shutil.which("node"), reason="Node solver unavailable")
def test_robot_hug_recheck_preserves_valid_runner_up():
    from pathlib import Path
    from elesim_pilot.robot_hug import RobotHug, HugModel

    hug = RobotHug.__new__(RobotHug)
    hug.model = HugModel(Path(__file__).resolve().parents[4] / "payload/data/policies/hug-d100")
    hug.demo = False
    hug.diameter = 100
    hug.base = np.eye(4)
    hug.node_from_base = np.eye(3)
    hug.target = np.array([.2, 0., .15])
    table = hug.model.capture
    hug.solver_xy = table.centers[0]
    hug.point = hug.model.capture_solution(hug.solver_xy, 1.)["point"]
    shift = .4 * (table.centers[1] - hug.solver_xy)
    assert table.select(hug.solver_xy + shift, 1.)["point"] != hug.point
    moved = np.eye(4)
    moved[:2, 3] = np.array([-shift[1], shift[0]]) / 1000
    hug.validate(moved, before_start=True)
    hug.validate(moved)
    assert hug.point == 1


def test_robot_hug_home_roll_four_degree_boundary():
    from elesim_pilot.robot_hug import require_home

    home = np.array([-.12, 0., np.deg2rad(-34.), np.deg2rad(34.)])
    for angle in (-4., 1.16, 4.):
        require_home(home + [0., np.deg2rad(angle), 0., 0.], home)
    for axis, offset in ((0, .00101), (1, np.deg2rad(4.01)), (2, .01501), (3, .01501), (1, np.nan)):
        for sign in (-1, 1):
            measured = home.copy()
            measured[axis] += sign * offset
            with pytest.raises(RuntimeError, match="Home"):
                require_home(measured, home)


@pytest.mark.parametrize("robot", [True, False])
def test_oct27_demo_plan_and_feedback_without_hardware(rig, robot):
    pytest.importorskip("torch")
    from elesim_pilot.pick.wrap import WrapGraspConfig
    from elesim_pilot.reconstruction.hug import start_manual_hug, DEMO_PRESET

    root, _ = _robot_hug_fixture(rig)
    rig.h.motor_currents_ma = {str(i): 0 for i in range(1, 5)}
    rig.r.service.wrap_grasp_config = lambda: WrapGraspConfig(abort_roll_current_ma=4400)
    if not robot:
        rig.h.claw_closed = False
        rig.c.endpoints[0]["role"] = "sim"
        rig.c.trajectory_telemetry["q_source"] = "simulated"
    rig.s.target_x = 100.
    r = rig.r
    sim = NS(epoch=1, paused=False)
    scan = NS(route=lambda: ("sim", "boot", "lease"), simulation_status=lambda: sim,
              _checked_feedback=lambda: (None, np.eye(4), sim))
    start_manual_hug(r, scan, root, None, 100, robot_plan=robot, preset=DEMO_PRESET)
    r._worker.join(timeout=60)
    r.tick()
    assert r._phase == "ready" and not rig.sent, r._reason
    assert r.status()["hug_demo"] and r.status()["hug_diameter_mm"] == 100
    assert r._robot_hug.policy.cfg.abort_roll_current_ma == (4400 if robot else None)
    assert r._robot_hug.policy.cfg.abort_current_ma == 4400
    if robot:
        rig.h.motor_currents_ma["2"] = -4035
        assert r._robot_hug.checked_currents(rig.h)["2"] == -4035
        rig.h.motor_currents_ma["2"] = 4401
        with pytest.raises(RuntimeError, match="current limit"):
            r._robot_hug.checked_currents(rig.h)
        rig.h.motor_currents_ma["2"] = 0
        rig.h.motor_currents_ma["3"] = -4400
        assert r._robot_hug.checked_currents(rig.h)["3"] == -4400
        rig.h.motor_current_limits_ma = {"3": 2500}
        with pytest.raises(RuntimeError, match="current limit"):
            r._robot_hug.checked_currents(rig.h)
        rig.h.motor_currents_ma["3"] = 0
    np.testing.assert_allclose(r._target, [.368, .16, .55])
    np.testing.assert_allclose(r._plan[0][0], [-.12, 0., -np.deg2rad(34), np.deg2rad(34)])
    rig.s.target_x = -200.
    r.execute_arm_trajectory(r._plan_id, 100)
    for _ in range(2400):
        rig.time[0] = r._next_at
        if rig.sent:
            rig.h.q = SimQ(*rig.sent[-1][0])
        rig.c.telemetry_received_at = rig.time[0]
        rig.c.trajectory_telemetry["measurement_time_s"] = rig.time[0]
        rig.h.go2_base_timestamp_s = rig.time[0]
        r.tick()
        if not r.active:
            break
    assert r._phase == "completed", r._reason
    commands = np.array([q for q, _ in rig.sent])
    assert len(commands) > 500 and commands[:, 1].min() < -1.
    assert np.all(abs(np.diff(commands, axis=0)) <= r._robot_hug.max_step + 1e-9)
    assert abs(commands[-1, 1]) < 1e-6


@pytest.mark.parametrize("failure", ["cancel", "worker", "malformed", "collision", "timeout"])
def test_hug_validation_never_accepts_uncertain_worker_result(rig, monkeypatch, failure):
    r = rig.r
    killed = []
    process = NS(is_alive=lambda: False)
    reply = (dict(type="result", ok=False, error="collision") if failure == "collision"
             else dict(type="result", ok=True))
    channel = NS(send=lambda request: None, poll=lambda _: failure != "worker", recv=lambda: reply)
    monkeypatch.setattr(r, "_ensure_curobo_process", lambda: (process, channel))
    monkeypatch.setattr(r, "_terminate_curobo_process", lambda expected: killed.append(expected))
    if failure == "timeout":
        times = iter([0., 91.])
        monkeypatch.setattr("elesim_pilot.arm_trajectory.time", NS(monotonic=lambda: next(times)))
    hug = NS(base=np.eye(4), bounds=np.ones((4, 2)))
    with pytest.raises(RuntimeError):
        r._check_hug_path(hug, np.zeros((2001, 4)), (), r._generation - int(failure == "cancel"),
                          start=np.zeros(4), max_step=np.ones(4))
    assert killed == ([] if failure == "collision" else [process])
    assert not rig.sent


def _start_hug_playback(rig):
    _robot_hug_fixture(rig)
    r = rig.r
    r._plan_kind = "robot-hug"
    r._phase = "executing"
    r._robot_hug = NS(demo=False, validate=lambda base: None, guard=None,
                      bounds=np.array([[-.13, 0.], [-1.57, 1.57], [-.628, .628], [-.628, .628]]))
    r._last = np.array([-.13, 0., 0., 0.])
    r._plan = np.tile(r._last, (3, 1)), .01
    r._index = 0
    r._next_at = r._execution_started_at = rig.time[0]
    rig.h.q = SimQ(*r._last)
    r.tick()
    assert len(rig.sent) == 1 and r._phase == "executing"
    rig.time[0] = r._next_at


@pytest.mark.parametrize("trip", ["tracking", "bound", "stale", "fault", "lease", "stall", "cancel"])
def test_fixed_hug_breakers_stop_before_next_send(rig, trip):
    _start_hug_playback(rig)
    r = rig.r
    if trip == "tracking":
        rig.h.q = SimQ(-.12, 0., 0., 0.)
    elif trip == "bound":
        rig.h.q = SimQ(-.131, 0., 0., 0.)
    elif trip == "stale":
        rig.c.telemetry_received_at -= .4
    elif trip == "fault":
        rig.h.safety_fault = "overcurrent"
    elif trip == "lease":
        rig.c.lease_id = "replacement"
    elif trip == "stall":
        rig.time[0] += .26
    else:
        r.request_cancel()
    r.tick()
    assert len(rig.sent) == 1
    assert rig.released == [("robot", "boot", "lease")]
    assert r._phase == ("cancelled" if trip == "cancel" else "failed")


def test_feedback_wrap_still_sweeps_before_sending(rig):
    _start_hug_playback(rig)
    r = rig.r
    hug = r._robot_hug
    hug.demo = True
    hug.body = np.eye(4)
    hug.checked_currents = lambda host: {}
    hug.pending = r._last.copy()
    hug.next_demo_target = lambda *_: r._last.copy()
    hug.policy = NS(done=False)

    def reject(*args, **kwargs):
        raise ValueError("wrap sweep rejected")

    hug.guard = NS(require_path=reject)
    r.tick()
    assert r._phase == "failed" and r._reason == "wrap sweep rejected"
    assert len(rig.sent) == 1 and rig.released == [r._route]


@pytest.mark.skipif(not shutil.which("node"), reason="Node solver unavailable")
def test_hug_entry_rejection_never_issues_execute_id(rig):
    from elesim_pilot.arm_trajectory import q_values
    from elesim_pilot.reconstruction.hug import start_manual_hug
    from elesim_pilot.robot.arm.curobo import CuRoboError, hug_entry_samples

    policy, target = _robot_hug_fixture(rig)
    rig.h.q = SimQ(*(q_values(rig.h.q) + [0., .02, 0., 0.]))

    class RejectEntry(rig.r.planner_factory):
        def validate_hug_path(self, path, *, start, max_step):
            entry = hug_entry_samples(start, path[0], max_step)
            if np.any(np.isclose(entry[:, 1], .01)):
                raise CuRoboError("entry blocked")

    rig.r.planner_factory = RejectEntry
    start_manual_hug(rig.r, None, policy, target, 180, robot_plan=True)
    rig.r._worker.join(timeout=30)
    rig.r.tick()
    assert rig.r._phase == "failed" and rig.r._reason == "entry blocked"
    assert not rig.r._plan_id and not rig.sent


@pytest.mark.parametrize('failure', [False, True])
def test_startup_telemetry_is_independent_from_plan_channel(rig, monkeypatch, failure):
    import multiprocessing
    import time
    from elesim_pilot.arm_trajectory import _curobo_worker_process

    class Planner:
        def __init__(self, *args, **kwargs):
            pass

        def warmup(self, *, progress):
            progress('joint_warmup')
            progress('position_ik_warmup')
            if failure:
                raise RuntimeError('position IK failed')

    monkeypatch.setattr('elesim_pilot.robot.arm.curobo.CuRoboPlanner', Planner)
    monkeypatch.setattr('elesim_pilot.curobo_warmup.restore', lambda *_: 'reused')
    channel, sender = multiprocessing.Pipe(duplex=False)
    r = rig.r
    r._startup_channel = channel
    r._startup = dict(stage='starting', start=time.monotonic(), phases_s={}, cache=None, reason='')
    r._startup_process = NS(is_alive=lambda: True)
    sent = []
    _curobo_worker_process(NS(recv=lambda: {'type': 'stop'}, send=sent.append),
                           str(rig.tmp), str(r.world_path), r._digest(), startup_channel=sender)
    assert not sent
    report = r.status()['planner_startup']
    assert report['stage'] == ('failed' if failure else 'ready')
    assert report['cache'] == 'reused'
    assert list(report['phases_s']) == ['cache', 'loading', 'joint_warmup', 'position_ik_warmup', report['stage']]
    assert report['elapsed_s'] == report['phases_s'][report['stage']]
    assert r.status()['planner_startup'] == report
    if failure:
        assert report['reason'] == 'position IK failed'
    r._startup_process = NS(is_alive=lambda: False)
    exited = r.status()['planner_startup']
    assert exited['stage'] == ('failed' if failure else 'stopped')
    assert exited['reason'] == ('position IK failed' if failure else 'cuRobo worker exited')
    assert r.status()['planner_startup'] == exited
    r._close_curobo_process_locked()
    assert channel.closed and r.status()['planner_startup'] is None


def test_disabled_cuda_has_visible_startup_reason(rig, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "-1")
    rig.r.start_resident_planner()
    report = rig.r.status()["planner_startup"]
    assert report["stage"] == "failed" and "CUDA disabled" in report["reason"]
    assert not rig.sent


def test_failure_reports_stage_and_does_not_send_a_goal(rig):
    r = rig.r
    r._phase = 'planning'
    r._stage = 'Checking Robot Hug with cuRobo'
    r._result = (r._generation, 'collision at sample 11')
    r.tick()
    report = r.status()
    assert report['phase'] == 'failed' and report['reason'] == 'collision at sample 11'
    assert report['stage'] == 'Planning failed during Checking Robot Hug with cuRobo'
    assert not rig.sent


def test_late_execution_failure_keeps_accepted_request_across_rejection(rig, capsys):
    from elesim_pilot.operator import OperatorDispatcher, current_request_id
    dispatcher = OperatorDispatcher(rig.s, rig.r)
    execute = dict(operation="service_call", name="execute_arm_trajectory", args=["plan"])
    assert dispatcher.handle(dict(execute, request_id="execute-one"))["ok"]
    assert not dispatcher.handle(dict(execute, request_id="rejected-two"))["ok"]
    assert not current_request_id.get()
    rig.h.safety_fault = "overcurrent"
    rig.r.tick()
    report = rig.r.status()
    origin = report["failure_origin"]
    assert origin["request_id"] == "execute-one"
    assert origin == rig.r.status()["failure_origin"]
    assert f"{origin['failed_utc']} request='execute-one' Execution failed" in capsys.readouterr().out
    assert rig.released and not rig.sent
    assert "failure_origin" not in rig.r.cancel_arm_trajectory()


def test_late_planner_failure_keeps_plan_request(rig, monkeypatch):
    from elesim_pilot.operator import OperatorDispatcher
    def start(saved):
        rig.r._phase = "planning"
        return {"phase": "planning"}
    monkeypatch.setattr(rig.r, "_plan_arm_to_target", start)
    reply = OperatorDispatcher(rig.s, rig.r).handle(dict(
        operation="service_call", name="plan_arm_to_target", request_id="plan-one"))
    assert reply["ok"]
    rig.r._result = rig.r._generation, "collision at sample 11"
    rig.r.tick()
    assert rig.r.status()["failure_origin"]["request_id"] == "plan-one"
    assert not rig.sent


def test_execution_fault_keeps_interrupted_stage(rig):
    rig.r.execute_arm_trajectory('plan')
    rig.h.safety_fault = 'overcurrent'
    rig.r.tick()
    report = rig.r.status()
    assert report['phase'] == 'failed' and 'overcurrent' in report['reason']
    assert 'failure_origin' not in report
    assert 'Streaming timed path' in report['stage'] and 'waypoint 0' in report['stage']
    assert rig.released and not rig.sent


def test_resident_home_rejects_world_change_while_request_pending(rig):
    r = rig.r
    r._phase = 'idle'
    r._cuda_process = NS(is_alive=lambda: True)
    sent = []
    points = r._plan[0]
    polls = iter([False, True])
    r._cuda_connection = NS(send=sent.append, poll=lambda: next(polls),
                            recv=lambda: dict(type='home', positions=points))
    gen = r.resident_home_path(points[0], points[-1])
    assert next(gen) is None
    assert sent[0]['digest'] == r._digest()
    r.world_path.write_text('cuboid: {}')
    with pytest.raises(RuntimeError, match='world changed during planning'):
        next(gen)
    assert not rig.sent


def test_worker_never_caches_changed_world_under_previous_digest(rig, monkeypatch):
    from elesim_pilot.arm_trajectory import _curobo_worker_process

    worlds, replies = [], []
    class Planner:
        def __init__(self, model, *, world, body_from_plate):
            worlds.append(world)

        def plan_joint(self, start, goal):
            return NS(positions=[start, goal])

    monkeypatch.setattr('elesim_pilot.robot.arm.curobo.CuRoboPlanner', Planner)
    monkeypatch.setattr('elesim_pilot.curobo_warmup.restore', lambda *_: None)
    r = rig.r
    def sequence():
        old = dict(type='home', start=[0.]*4, goal=[.1]*4, digest=r._digest())
        r.world_path.write_text('cuboid: {}')
        yield old
        yield dict(old, digest=r._digest())
        r.world_path.write_text('{}')
        yield old
        yield dict(type='stop')
    requests = sequence()
    _curobo_worker_process(NS(recv=lambda: next(requests), send=replies.append),
                           str(rig.tmp), str(r.world_path))
    results = [item for item in replies if item['type'] != 'stage']
    assert 'world changed' in results[0]['error']
    assert [item['type'] for item in results[1:]] == ['home', 'home']
    assert worlds == [{'cuboid': {}}, {}]


def test_planned_stream_waits_for_native_consumption_and_new_measurements(rig):
    from elesim_protocol.payloads import ARM_STREAM_CAPABILITY

    r, c = rig.r, rig.c
    c.endpoints[0]["capabilities"] = [ARM_STREAM_CAPABILITY]
    c.trajectory_telemetry["arm_profile"] = "normal"
    c.send_trajectory_q = lambda q, route, stream: rig.sent.append(stream)
    r.execute_arm_trajectory("plan")

    def advance():
        rig.time[0] = c.telemetry_received_at = r._next_at
        r.tick()

    for _ in range(3):
        advance()
    stream_id = rig.sent[0]["id"]
    assert rig.sent == [dict(id=stream_id, count=3, period_us=50000, index=i) for i in range(3)]
    rig.h.q = SimQ(-.0996, 0., 0., 0.)
    for stale in (dict(id="old", received=3, consumed=3),
                  dict(id=stream_id, received=3, consumed=2)):
        c.trajectory_telemetry["arm_stream"] = stale
        for _ in range(4):
            advance()
        assert r.status()["phase"] == "settling"
    c.trajectory_telemetry["arm_stream"] = dict(id=stream_id, received=3, consumed=3)
    for _ in range(3):
        advance()
    assert r.status()["phase"] == "completed"
    assert len(rig.sent) == 3 and not c.arm_stream_active


@pytest.fixture
def prepared_path(rig):
    from elesim_protocol.payloads import ARM_PATH_CAPABILITY, ARM_STREAM_CAPABILITY

    r, c = rig.r, rig.c
    c.endpoints[0]["capabilities"] = [ARM_PATH_CAPABILITY, ARM_STREAM_CAPABILITY]
    c.trajectory_telemetry["arm_profile"] = "normal"
    rig.commanded = []
    c.state_sink.remember_trajectory_q = rig.commanded.append

    def record(path, route):
        assert route == ("robot", "boot", "lease")
        rig.sent.append(path)

    def report(state, received=3, consumed=0, *, ident=None, elapsed=.025, fresh=True):
        c.trajectory_telemetry["arm_path"] = dict(
            state=state, received=received, consumed=consumed, id=ident or rig.sent[0]["id"])
        rig.time[0] += elapsed
        if fresh:
            c.telemetry_received_at = rig.time[0]
        r.tick()

    c.send_arm_path = record
    rig.report = report
    return rig


def test_prepared_path_bounded_chunks_and_start_fence(prepared_path):
    rig = prepared_path
    r = rig.r
    positions = np.linspace(r._start, [-.05, 0., 0., 0.], 2001)
    r._plan = positions, .01
    r.execute_arm_trajectory("plan")
    r.tick()
    rig.report("ready", received=2001, ident="stale")
    assert len(rig.sent) == 4 and not rig.commanded and not r._index
    for n in [512, 1024, 1536]:
        rig.report("loading", received=n)
        assert r._index == 0 and r.active
    chunks = rig.sent.copy()
    assert [x["offset"] for x in chunks] == list(range(0, 2001, 128))
    assert all(x["op"] == "chunk" and x["count"] == 2001 and x["period_us"] == 10000
               and x["id"] == chunks[0]["id"] for x in chunks)
    np.testing.assert_array_equal([q for x in chunks for q in x["points"]], positions)
    rig.report("loading", received=2001)
    assert rig.sent == chunks
    rig.report("ready", received=2001)
    assert rig.sent[-1] == dict(op="start", id=chunks[0]["id"], start_q=r._start.tolist())
    assert not rig.commanded and r._index == 0
    assert r._execution_started_at == rig.time[0]
    rig.report("ready", received=2001, elapsed=.03)
    assert rig.sent[-1] == dict(op="keepalive", id=chunks[0]["id"])
    assert not rig.commanded
    rig.h.q = SimQ(*positions[1000])
    rig.report("running", received=2001, consumed=1001)
    assert r._index == 1001 and rig.commanded == [positions[1000].tolist()]
    assert r._tracking["error"] == [0.]*4
    r.cancel_arm_trajectory()
    assert not rig.c.arm_stream_active and rig.released == [r._route]
    r.tick()
    assert len(rig.sent) == 19


def test_prepared_path_requires_native_completion_and_fresh_measurements(prepared_path):
    rig = prepared_path
    r = rig.r
    r.execute_arm_trajectory("plan")
    r.tick()
    rig.report("ready")
    rig.report("running", consumed=2)
    rig.h.q = SimQ(*r._plan[0][-1])
    for _ in range(3):
        rig.report("running", consumed=2)
    assert r._index == 2 and r._phase == "executing"
    count = len(rig.sent)
    rig.report("completed", consumed=3)
    rig.report("completed", consumed=3, elapsed=.06, fresh=False)
    rig.report("completed", consumed=3, elapsed=.06)
    assert r._phase == "settling"
    rig.report("completed", consumed=3, elapsed=.06)
    assert r._phase == "completed" and len(rig.sent) == count
    assert not rig.c.arm_stream_active and not rig.released
    assert rig.commanded[-1] == r._plan[0][-1].tolist()


@pytest.mark.parametrize("failure", [
    "moved", "stale", "profile", "abort", "incomplete", "early", "expired",
    "tracking", "regression", "lease", "cancel", "timeout", "world",
])
def test_prepared_path_fails_closed(prepared_path, failure):
    rig = prepared_path
    r, c = rig.r, rig.c
    r.execute_arm_trajectory("plan")
    r.tick()
    if failure == "moved":
        rig.h.q = SimQ(-.098, 0., 0., 0.)
    elif failure == "stale":
        c.telemetry_received_at -= .5
    elif failure == "profile":
        c.trajectory_telemetry["arm_profile"] = "compliant"
    elif failure == "expired":
        r._prepared_at -= 121.
    elif failure == "world":
        r.world_path.write_text("changed")
    elif failure == "lease":
        c.lease_id = "another"
    elif failure == "cancel":
        r.request_cancel()
    elif failure in {"regression", "tracking"}:
        rig.report("ready")
        rig.report("running", consumed=2)
    count = len(rig.sent)
    if failure == "tracking":
        rig.h.q = SimQ(-.0998, .121, 0., 0.)
        rig.report("running", consumed=2)
    elif failure == "regression":
        rig.report("running", consumed=1)
    elif failure == "stale":
        rig.report("ready", fresh=False)
    elif failure == "abort":
        rig.report("aborted")
    elif failure == "incomplete":
        rig.report("ready", received=2)
    elif failure == "early":
        rig.report("running", consumed=1)
    elif failure == "timeout":
        for _ in range(32):
            rig.report("loading", received=1, elapsed=.1)
    else:
        rig.report("ready")
    assert len(rig.sent) == count and not c.arm_stream_active
    assert rig.released == [r._route]
    assert r._phase == ("cancelled" if failure == "cancel" else "failed")


@pytest.mark.parametrize("profile", ["compliant", "custom", "unknown"])
def test_prepared_path_preserves_non_normal_execution(prepared_path, profile):
    rig = prepared_path
    rig.c.trajectory_telemetry["arm_profile"] = profile
    rig.r.execute_arm_trajectory("plan")
    rig.r.tick()
    assert rig.sent == [(rig.r._plan[0][0].tolist(), rig.r._route)]


def test_prepared_path_keepalive_without_fresh_progress_then_revoke(prepared_path):
    rig = prepared_path
    r = rig.r
    r.execute_arm_trajectory("plan")
    r.tick()
    rig.report("ready")
    while rig.time[0] - rig.c.telemetry_received_at < .4 and r.active:
        rig.time[0] += .025
        r.tick()
    assert [m["op"] for m in rig.sent[:2]] == ["chunk", "start"]
    assert all(m["op"] == "keepalive" for m in rig.sent[2:])
    assert 12 <= len(rig.sent[2:]) <= 14
    assert r._phase == "failed" and rig.released == [r._route]


def test_upper_mount_button_sends_signed_multiturn_path_to_sim_only(rig):
    from pathlib import Path
    import json
    from elesim_pilot.config import load_app_config
    from elesim_pilot.reconstruction.hug import start_manual_hug, upper_179_commands

    policy, scan, profile = _servo_sim_hug_fixture(rig)
    root = Path(__file__).resolve().parents[4] / "payload"
    rig.c.mapping = load_app_config(str(root / "config/pilot/config.yaml")).mapping_config
    assert (rig.c.mapping.roll_u_min, rig.c.mapping.roll_u_max) == (-180., 540.)
    rig.r.model_dir = root / 'data/models/planning/zed-mini'
    urdf = root / 'data/models/assemblies/zed-mini/robot.physics.urdf'
    target = [.407, .102, .55]
    rig.s.target_x, rig.s.target_y, rig.s.target_z = target
    with pytest.raises(ValueError, match='physics differ'):
        start_manual_hug(rig.r, scan, policy, target, 100)
    profile['model_sha256'] = hashlib.sha256(urdf.read_bytes()).hexdigest()
    data = {k: v for k, v in profile.items() if k not in ('sha256', 'mirroring')}
    profile['sha256'] = hashlib.sha256(json.dumps(data, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    start_manual_hug(rig.r, scan, policy, target, 100)
    rig.r._worker.join(timeout=10)
    rig.time[0] = rig.c.telemetry_received_at = 10.5
    rig.r.tick()
    assert rig.r._phase == 'executing' and len(rig.sent) == 1, rig.r._reason
    msg = rig.sent[0]
    assert msg['operation'] == 'start_hug' and msg['dt_s'] == .01
    path = np.asarray(msg['q'])
    np.testing.assert_array_equal(path, upper_179_commands(policy))
    assert path.shape == (2206, 4)
    assert np.all(path[805:1306, 1] == np.pi/2)
    assert np.all(path[1605:, 1] == np.pi)
    assert np.all(np.diff(path[1305:, 1]) >= 0)
    assert np.all(path[805:, [0, 2, 3]] == path[805, [0, 2, 3]])
