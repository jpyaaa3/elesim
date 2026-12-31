"""Operator intents through live coordinate mapping, certificate and target publisher."""
from pathlib import Path
import time
import threading
from types import SimpleNamespace as NS

import numpy as np
import pytest

from elesim_pilot.arm_trajectory import ArmTrajectory, q_values
from elesim_pilot.connection import PilotConnection
from elesim_pilot.config import load_app_config
from elesim_pilot.main import _ControlFacade
from elesim_pilot.operator import OperatorDispatcher
from elesim_pilot.pick import ControlClient
from elesim_pilot.robot.arm.manual_collision import ManualArmCollision
from elesim_pilot.robot.arm.swept_bounds import sphere_intervals
from elesim_pilot.runtime import build_control_runtime
from elesim_protocol import SimQ

ROOT = Path(__file__).resolve().parents[4]
CONFIG = ROOT / 'payload/config/pilot/config.yaml'
MODEL = ROOT / 'payload/data/models/planning/zed-mini'


@pytest.fixture(scope='module')
def checker():
    return ManualArmCollision(MODEL)


@pytest.fixture
def rig(checker):
    messages = []
    client = ControlClient(cfg=load_app_config(str(CONFIG)).mapping_config)
    client.attach_sender(lambda msg, *, force: messages.append(msg))
    client.target_changed('sim')
    client.peer_connected(True)
    service = build_control_runtime(str(CONFIG), client).service
    connection = PilotConnection(pilot_id='pilot', initial_target='sim', mapping=client.cfg, state_sink=client)
    connection.active_target, connection.lease_id = 'sim', 'lease'
    connection.endpoints = [dict(endpoint_id='sim', role='sim', instance_id='sim-boot')]
    connection._connection_thread_ident = threading.get_ident()
    connection._active_endpoint = NS(send=lambda kind, **kw: messages.append(kw['payload']))
    facade = _ControlFacade(service, connection, dds_settings=None)
    facade._manual_collision = checker
    facade._arm_trajectory = ArmTrajectory(connection, service, service.state, model_dir=MODEL, world_path=None)
    connection.motion_guard = facade._home_allows_motion
    operator = OperatorDispatcher(service.state, facade)

    def measure(q, *, z=.30, pitch=0, stamp=None, sim_time=None):
        stamp = time.time() if stamp is None else stamp
        client.accept_telemetry(dict(q=q, claw_closed=False, go2_base_timestamp_s=stamp,
                                go2_base_sim_time_s=stamp if sim_time is None else sim_time,
                                go2_base_rpy=[0, pitch, 0], go2_base_pos=[0, 0, z],
                                go2_base_lin_vel_body=[0]*3, go2_base_ang_vel=[0]*3))
        connection._arm_frame_route = connection.motion_route()
        connection._measured_arm_q = tuple(q)
        connection.trajectory_telemetry['measurement_time_s'] = stamp
        connection.telemetry_received_at = time.monotonic()
        service.state.set_q(*q)

    def select_robot():
        descriptor = connection.endpoints[0]
        descriptor['role'] = 'robot'
        connection._known_robots[descriptor['endpoint_id']] = descriptor
        connection.trajectory_telemetry.update(q_source='measured', go2_pose_source='measured')

    def call(name, *args):
        return operator.handle(dict(request_id='manual', operation='service_call', name=name, args=args))

    def roll(goal):
        actual = client.q_to_control_u(linear_m=-.1, roll_rad=goal, theta1_rad=0., theta2_rad=0.)
        return call('apply_partial_control_u', {'roll': service._actual_to_display_u(actual).u_roll})

    return NS(facade=facade, select_robot=select_robot, measure=measure, call=call, roll=roll, messages=messages, service=service,
              connection=connection, client=client)


def test_pilot_starts_and_resets_at_mounted_home_without_sending_a_motion(rig):
    service = rig.service
    state = service.state
    home = [-.12, 0., np.deg2rad(-34.), np.deg2rad(34.)]
    np.testing.assert_allclose(q_values(service.home_control_goal()), home, atol=1e-10)
    np.testing.assert_allclose([state.linear, state.roll, state.theta1, state.theta2], home, atol=1e-10)
    state.set_q(-.07, .1, .2, -.1)
    state.set_claw_closed(True)
    service._reset_pilot_readback_after_sim_reset()
    np.testing.assert_allclose([state.linear, state.roll, state.theta1, state.theta2], home, atol=1e-10)
    assert not state.claw_closed
    assert not rig.messages


@pytest.mark.parametrize('linear,bend1,bend2,reason', [
    (-.001, .18, .056, 'floor'),
    (-.019815, .381637, -.474031, 'Go2 body'),
])
def test_large_roll_endpoints_clear_but_sweep_blocked(rig, checker, linear, bend1, bend2, reason):
    # Both endpoint poses clear the real housing, fixed body and level floor.
    start = [linear, -1.49, bend1, bend2]
    end = [linear, 1.49, bend1, bend2]
    mount = rig.service._go2_arm_mount
    body = mount.arm_base_world_transform([0]*3, [0]*3)
    world = mount.arm_base_world_transform([0, 0, .30], [0]*3)
    for q in (start, end):
        checker.require_path(q, q, world, body)
    rig.measure(start)
    response = rig.roll(end[1])
    assert not response['ok'] and reason in response['error']
    assert not rig.messages
    assert rig.service.state.roll == start[1]
    assert rig.client.last_commanded_q is None


def test_clear_large_roll_publishes_one_target_immediately(rig):
    rig.measure([-.12, -1., -.4, .2])
    response = rig.roll(1.)
    assert response['ok'], response
    assert len(rig.messages) == 1
    assert rig.messages[0]['q'] == pytest.approx([-.12, 1., -.4, .2])


def test_robot_operator_presets_and_slider_use_manual_arm_only(rig, checker, manual_library):
    from elesim_pilot.robot.arm.predicted_manual import PredictedManualCollision, ServoProfile

    rig.facade._predicted_manual = PredictedManualCollision(
        checker, ServoProfile(rig.service.control_mapping()), manual_library)
    rig.select_robot()
    rig.measure([-.12, -1., -.4, .2])
    assert rig.roll(1.)['ok']
    rig.measure([-.01, 0., 0., 0.])
    assert rig.call('home_controls')['ok']
    rig.measure(rig.messages[-1]['q'])
    assert rig.call('extend_arm_controls')['ok']
    assert len(rig.messages) == 3
    for msg in rig.messages:
        assert msg['source'] == 'manual_arm'
        assert set(msg) == {'source', 'command', 'q'}


@pytest.mark.parametrize('action', ['home_controls', 'extend_arm_controls'])
@pytest.mark.parametrize('bend,allowed', [(.357, True), (.405, False)])
def test_robot_preset_uses_only_basic_margin_without_detour(rig, checker, manual_library, action, bend, allowed):
    from elesim_pilot.robot.arm.predicted_manual import PredictedManualCollision, ServoProfile

    rig.select_robot()
    rig.facade._predicted_manual = PredictedManualCollision(
        checker, ServoProfile(rig.service.control_mapping()), manual_library)
    rig.measure([-.039, 0., bend, -.545])
    result = rig.call(action)
    assert rig.facade._home_return is None
    if allowed:
        assert result['ok'] and len(rig.messages) == 1
    else:
        assert not result['ok'] and 'blocked' in result['error']
        assert not rig.messages


def test_home_commands_zero_roll_and_blocks_on_body_collision(rig):
    rig.service.set_display_offset('roll', -9.)  # Explicit nonzero calibration for this regression.
    rig.measure([-.039, 0., .357, -.545])
    response = rig.call('home_controls')
    assert not response['ok'] and 'Go2 body' in response['error']
    assert not rig.messages
    goal = q_values(rig.service._control_goal(u_linear=240, u_roll=180, u_s1=10, u_s2=10))
    assert goal[1] != 0.
    goal[1] = 0.
    rig.measure((goal + [.015, .05, .04, -.08]).tolist())
    response = rig.call('home_controls')
    assert response['ok'], response
    assert len(rig.messages) == 1
    assert rig.messages[0]['q'] == pytest.approx(goal)


def test_home_with_two_clear_endpoints_cannot_sweep_through_the_folded_arm(rig, checker):
    home = q_values(rig.service.home_control_goal())
    start = home.copy()
    start[1] = 1.55
    mount = rig.service._go2_arm_mount
    world = mount.arm_base_world_transform([0, 0, .30], [0]*3)
    body = mount.arm_base_world_transform([0]*3, [0]*3)
    for q in (start, home):
        checker.require_path(q, q, world, body)
    rig.measure(start.tolist())
    result = rig.call('home_controls')
    assert result['ok']
    for _ in range(100):
        rig.measure(start.tolist())
        rig.facade.tick_home()
        if rig.facade._home_return is None:
            break
    assert rig.facade._home_return is None
    assert rig.service.state.ik_status_msg == 'No certified Home detour found'
    assert not rig.messages


def test_detour_rechecks_from_measured_waypoint_and_stops_on_changed_floor(rig, checker, monkeypatch):
    # Saved see-total-motion scan return, previously rejected as a manual target.
    start = [-.03932875767350197, 1.527275800704956, -.27937707901000974, -.09780119061470031]
    rig.measure(start)
    assert rig.call('home_controls')['ok']
    for _ in range(250):
        rig.measure(start)
        rig.facade.tick_home()
        if rig.messages:
            break
    assert len(rig.messages) == 1
    first = np.array(rig.messages[0]['q'])
    assert not np.allclose(first, q_values(rig.service.home_control_goal()))
    rig.facade.tick_home()
    assert len(rig.messages) == 1
    observed = []
    original = checker.require_path
    def record(q, *args, **kwargs):
        observed.append(q.copy())
        return original(q, *args, **kwargs)
    monkeypatch.setattr(checker, 'require_path', record)
    actual = first.copy()
    actual[1] -= .002
    rig.measure(actual.tolist(), z=.02, pitch=1.2)
    rig.facade.tick_home()
    np.testing.assert_allclose(observed, [actual])
    assert rig.facade._home_return is None
    assert [m for m in rig.messages if 'q' in m] == [rig.messages[0]]


def test_detour_cannot_resume_after_lease_change(rig):
    start = [-.03932876, 1.5272758, -.27937708, -.09780119]
    rig.measure(start)
    assert rig.call('home_controls')['ok']
    assert rig.facade._home_return is not None
    blocked = rig.roll(.5)
    assert not blocked['ok'] and 'Home return in progress' in blocked['error'], blocked
    rig.connection.lease_id = 'replacement'
    rig.facade.tick_home()
    assert rig.facade._home_return is None and not rig.messages
    assert rig.service.state.ik_status_msg == 'Home return lost its control route'


def test_old_measurement_cannot_start_move(rig):
    rig.measure([-.12, 0, -.59, .59])
    rig.connection.telemetry_received_at -= 1.
    result = rig.call('home_controls')
    assert not result['ok'] and 'fresh measured joint telemetry' in result['error'], result
    assert not rig.messages


def test_joint_interval_encloses_independently_moving_spheres(checker):
    arm = checker.geometry.arm
    mid = np.array([-.10, -.3, .1, -.2])
    width = np.array([.015, .2, .04, .06])
    centers, extents = sphere_intervals(arm, mid, width)
    for q in np.random.default_rng(10).uniform(mid-width, mid+width, (24, 4)):
        poses = arm.link_poses(q)
        for name in arm.names:
            actual = arm.local[name] @ poses[name][:3, :3].T + poses[name][:3, 3]
            assert np.all(abs(actual-centers[name]) <= extents[name]+1e-12)


def test_robot_drag_checks_only_measured_to_new_goal(rig, checker, manual_library):
    from elesim_pilot.robot.arm.predicted_manual import PredictedManualCollision, ServoProfile

    rig.select_robot()
    rig.facade._predicted_manual = PredictedManualCollision(
        checker, ServoProfile(rig.service.control_mapping()), manual_library)
    start = [-.001, -1.49, .24, .1]
    rig.measure(start)
    rig.client.remember_trajectory_q([start[0], 1.49, *start[2:]])
    assert rig.roll(start[1])['ok']
    assert rig.messages[-1]['q'] == pytest.approx(start)
    assert rig.roll(1.49)['ok']
    assert len(rig.messages) == 2
    limited = rig.messages[-1]['q']
    assert start[1] < limited[1] < 0.
    assert rig.client.last_commanded_q.roll_rad == limited[1]


def test_superseded_goal_still_in_flight_is_included(rig):
    # The new target is already at the measured pose. A different roll
    # setpoint could still have reached the endpoint between telemetry ticks.
    start = [-.001, -1.49, .18, .056]
    rig.measure(start)
    rig.client.send_target_q(SimQ(start[0], 1.49, *start[2:]), source='slider')
    rig.messages.clear()
    result = rig.roll(start[1])
    assert not result['ok'] and 'floor' in result['error']
    assert not rig.messages


def test_body_and_housing_enclosures_match_shipped_geometry():
    from xml.etree import ElementTree
    from elesim_pilot.robot.arm.manual_collision import _BODY_MIN, _BODY_MAX, _HOUSING_LOW, _HOUSING_HIGH
    bundle = ROOT / 'payload/data/models/assemblies/zed-mini'
    doc = ElementTree.parse(bundle / 'robot.urdf')
    trunk = doc.find(".//link[@name='base']/collision/geometry/box")
    np.testing.assert_allclose(np.fromstring(trunk.get('size'), sep=' '), _BODY_MAX[0]-_BODY_MIN[0])
    offset = np.zeros(3)
    for i, name in enumerate(('Head_upper', 'Head_lower'), 1):
        joint = doc.find(f".//joint[@name='{name}_joint']/origin")
        offset += np.fromstring(joint.get('xyz'), sep=' ')
        shape = doc.find(f".//link[@name='{name}']/collision/geometry")[0]
        radius = float(shape.get('radius'))
        half = np.array([radius, radius, float(shape.get('length'))/2 if i == 1 else radius])
        np.testing.assert_allclose(_BODY_MIN[i], offset-half)
        np.testing.assert_allclose(_BODY_MAX[i], offset+half)
    mesh = doc.find(".//link[@name='housing']/collision/geometry/mesh")
    with (bundle / mesh.get('filename')).open() as stream:
        vertices = np.array([line.split()[1:4] for line in stream if line.startswith('v ')], dtype=float)
    np.testing.assert_allclose(vertices.min(0), _HOUSING_LOW)
    np.testing.assert_allclose(vertices.max(0), _HOUSING_HIGH)
    for side, expected in [('left', [-.02, 0]), ('right', [0, .02])]:
        joint = doc.find(f".//joint[@name='j_gripper_base_claw_{side}']")
        assert joint.find('axis').get('xyz') == '0 0 1'
        limit = joint.find('limit')
        assert [float(limit.get(k)) for k in ('lower', 'upper')] == expected


def test_first_drag_preserves_measured_untouched_axes_even_with_stale_panel(rig):
    rig.measure([-.12, -.2, -.4, .2])
    rig.service.state.set_q(-.05, -.5, .25, -.45)
    assert rig.roll(-.18)['ok']
    assert rig.messages[-1]['q'] == pytest.approx([-.12, -.18, -.4, .2])


@pytest.mark.parametrize('unsafe', [False, True])
def test_resident_home_certifies_whole_route_before_motion(rig, monkeypatch, unsafe, tmp_path):
    world = tmp_path / "world.yaml"
    world.write_text("{}")
    rig.facade._arm_trajectory.world_path = world
    start = np.array([-.103426, -1.53354, .08670, -.38473])
    goal = q_values(rig.service.home_control_goal())
    points = np.linspace(start, goal, 86)
    if unsafe:
        points[-2] = [-.039, 0., .357, -.545]
    calls = []
    def plan(left, right):
        calls.append((left.copy(), right.copy()))
        yield None
        return np.repeat(points, 2, axis=0)
    monkeypatch.setattr(ArmTrajectory, 'resident_available', property(lambda _: True))
    monkeypatch.setattr(rig.facade._arm_trajectory, 'resident_home_path', plan)
    rig.measure(start.tolist())
    assert rig.call('home_controls')['ok']
    rig.facade.tick_home()
    assert rig.facade._home_return.waiting_for_planner
    assert not rig.messages
    # The planner cooperatively yields on an 8ms slice. A fixed poll count
    # varies with CPU contention and does not model an operator deadline.
    end = time.monotonic() + 20.
    while time.monotonic() < end:
        run = rig.facade._home_return
        if run is None:
            break
        if len(rig.messages) == 1:
            # Even an on-target value is insufficient with an old sample stamp.
            rig.measure(rig.messages[0]['q'])
            rig.connection.trajectory_telemetry['measurement_time_s'] = run.measurement_stamp
            rig.facade.tick_home()
            assert len(rig.messages) == 1
        rig.measure(rig.messages[-1]['q'] if rig.messages else start.tolist())
        rig.facade.tick_home()
    assert rig.facade._home_return is None
    assert len(calls) == 1
    if unsafe:
        assert not rig.messages
        assert 'manual arm path blocked' in rig.service.state.ik_status_msg
    else:
        assert 1 < len(rig.messages) < len(points)
        assert rig.messages[-1]['q'] == pytest.approx(goal)


def test_shortcut_must_clear_configured_world_even_when_manual_sweep_is_clear(rig, checker):
    from elesim_pilot.robot.arm.return_path import require_home_shortcut
    goal = q_values(rig.service.home_control_goal())
    start = goal + [.005, .05, .02, -.02]
    mount = rig.service._go2_arm_mount
    world = mount.arm_base_world_transform([0, 0, .30], [0]*3)
    body = mount.arm_base_world_transform([0]*3, [0]*3)
    checker.require_path(start, goal, world, body)
    obstacle = checker.geometry._centers((start + goal) / 2)[-1]
    with pytest.raises(ValueError, match='world obstacle'):
        require_home_shortcut(checker, start, goal, world, body, None,
                              [(obstacle, np.eye(3), np.full(3, .02))])


@pytest.mark.parametrize('adjacent_blocked', [False, True])
def test_fourth_home_command_retries_original_indices(rig, monkeypatch, adjacent_blocked):
    from elesim_pilot.robot.arm import return_path
    start = np.array([-.103426, -1.53354, .08670, -.38473])
    goal = q_values(rig.service.home_control_goal())
    points = np.linspace(start, goal, 86)
    def plan(*args):
        yield None
        return points
    def compact(guard, start, steps, *args):
        yield None
        return [0, 1, 2, 7, *range(8, len(steps))]
    original = return_path.require_home_shortcut
    rejected = []
    def recheck(guard, left, right, world, body, previous, boxes):
        if len(rig.messages) == 3:
            if previous is None:
                raise ValueError('broad precheck blocked')
            assert previous == pytest.approx(points[3])
            rejected.append(right.copy())
            if adjacent_blocked or not np.array_equal(right, points[4]):
                raise ValueError('blocked during measured recheck')
        return original(guard, left, right, world, body, previous, boxes)
    monkeypatch.setattr(ArmTrajectory, 'resident_available', property(lambda _: True))
    monkeypatch.setattr(rig.facade._arm_trajectory, 'resident_home_path', plan)
    monkeypatch.setattr(return_path, 'compact_home_path', compact)
    monkeypatch.setattr(return_path, 'require_home_shortcut', recheck)
    rig.measure(start.tolist())
    assert rig.call('home_controls')['ok']
    for _ in range(300):
        if rig.facade._home_return is None:
            break
        rig.measure(rig.messages[-1]['q'] if rig.messages else start.tolist())
        rig.facade.tick_home()
    assert rig.facade._home_return is None
    np.testing.assert_allclose(rejected, points[[8, 5, 4]])
    targets = [m['q'] for m in rig.messages if 'q' in m]
    if adjacent_blocked:
        assert len(targets) == 3
    else:
        assert targets[3] == pytest.approx(points[4])
        assert targets[-1] == pytest.approx(goal)
        assert sum(np.array_equal(q, goal) for q in targets) == 1


def test_home_preflight_reuses_only_contained_sweeps_in_matching_frames(checker, monkeypatch):
    from elesim_pilot.robot.arm.manual_collision import HomePreflightCollision
    world = np.eye(4)
    body = np.eye(4)
    preflight = HomePreflightCollision(checker, world, body)
    low = np.array([-.12, -.1, -.6, .5])
    high = np.array([-.10, .1, -.5, .56])
    interior = (low + high) / 2
    calls = []
    def certificate(self, *args):
        calls.append(args)
        if len(calls) != 1:
            raise ValueError('uncertified')
    monkeypatch.setattr(ManualArmCollision, 'require_path', certificate)
    preflight.require_path(low, high, world, body)
    preflight.require_path(low, interior, world.copy(), body.copy(), previous=high)
    assert len(calls) == 1
    with pytest.raises(ValueError, match='uncertified'):
        preflight.require_path(low, interior, world, body, previous=high + [.01, 0, 0, 0])
    moved = world.copy()
    moved[2, 3] += .001
    for frames in [(moved, body), (world, moved)]:
        with pytest.raises(ValueError, match='uncertified'):
            preflight.require_path(low, interior, *frames)
    with pytest.raises(ValueError, match='uncertified'):
        HomePreflightCollision(checker, world, body).require_path(low, interior, world, body)


def test_home_keeps_original_indices_for_unsupported_world():
    from elesim_pilot.robot.arm.return_path import compact_home_path
    gen = compact_home_path(None, None, [1, 2, 3], None, None, None, None)
    with pytest.raises(StopIteration) as done:
        next(gen)
    assert done.value.value == [0, 1, 2]

@pytest.mark.parametrize("invalidate", [False, True])
def test_home_prepares_during_motion_but_waits_for_measured_arrival(rig, monkeypatch, invalidate):
    from collections import deque
    from elesim_pilot.main import _HomeReturn

    goal = q_values(rig.service.home_control_goal())
    waypoint = goal + [.004, .06, .02, -.02]
    start = waypoint + [.004, .05, .02, -.02]
    run = _HomeReturn(rig.connection.motion_route(), (x for x in ()), time.monotonic()+10,
                      steps=[waypoint, goal], world_boxes=[], pending=deque([0, 1]))
    rig.facade._home_return = run
    rig.measure(start.tolist())
    rig.facade.tick_home()
    assert len(rig.messages) == 1 and run.prepared is not None
    checked = []
    original = rig.facade._manual_collision.require_path
    def record(*args, **kw):
        checked.append(args)
        return original(*args, **kw)
    monkeypatch.setattr(rig.facade._manual_collision, 'require_path', record)
    rig.measure(start.tolist())
    rig.facade.tick_home()
    assert len(rig.messages) == 1
    cert = run.prepared
    _, _, world, body = rig.facade._manual_feedback()
    assert cert.covers(1, waypoint, waypoint, world, body)
    assert not cert.covers(1, start, waypoint, world, body)
    assert not cert.covers(1, waypoint, start, world, body)
    tilted = world.copy()
    tilted[2, :3] = -world[2, :3]
    assert not cert.covers(1, waypoint, waypoint, tilted, body)
    rig.measure(waypoint.tolist(), z=.28 if invalidate else .30)
    rig.facade.tick_home()
    assert len(checked) == int(invalidate)
    assert len(rig.messages) == 2 and rig.messages[-1]['q'] == pytest.approx(goal)
    rig.measure(goal.tolist())
    rig.facade.tick_home()
    assert rig.facade._home_return is None


@pytest.mark.parametrize("after_scan,mode,mirroring", [
    (False, 'ideal', False), (True, 'ideal', False), (True, 'position', False),
    (True, 'ideal', True),
])
def test_timed_home_sends_one_path_and_requires_measured_completion(rig,tmp_path,after_scan,mode,mirroring):
    from elesim_pilot.robot.arm.timed_home import run_home
    world=tmp_path/'world.yaml'
    world.write_text('{}')
    goal=q_values(rig.service.home_control_goal())
    start=goal+[.002,.25,.01,-.01]
    rig.measure(start.tolist())
    sent=[];report={}
    observed = rig.facade._manual_collision.geometry if after_scan else None
    job=run_home(NS(world_path=world),rig.facade._manual_collision,rig.facade._manual_feedback,
        goal,{'dt_s':.01,'command_slew_per_s':[.05,1.,.3,.3],
              'arm_control_mode':mode,'mirroring':mirroring},sent.append,lambda:report,observed=observed)
    next(job)
    assert sent==[]
    next(job)
    assert [x['operation'] for x in sent]==['start_home']
    samples=np.array(sent[0]['q'])
    assert np.all(abs(np.diff(samples,axis=0))<=[.000501,.010001,.003001,.003001])
    if after_scan:
        assert len(samples)-1 == (50 if mode == 'ideal' and not mirroring else 150)
        increments = np.abs(np.diff(samples[:,1]))
        assert max(increments[0], increments[-1]) < max(increments)*.1
    assert samples[-1]==pytest.approx(goal)
    report.update(id=sent[0]['id'],state='completed',tick=len(samples)-1)
    next(job)
    rig.measure(goal.tolist())
    with pytest.raises(StopIteration):next(job)
    assert len(sent)==1


def test_mobile_home_yields_to_feedback_while_certifying(rig, tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event
    from elesim_pilot.robot.arm.timed_home import run_home

    world = tmp_path / 'world.yaml'
    world.write_text('{}')
    goal = q_values(rig.service.home_control_goal())
    rig.measure((goal + [.002, .06, .01, -.01]).tolist())
    # This test stalls the worker on purpose. Keep feedback age independent
    # of wall-clock scheduling while verifying the generator yields.
    measurement_time = rig.connection.telemetry_received_at
    rig.facade._arm_trajectory.clock = lambda: measurement_time
    sent = []
    release = Event()
    with ThreadPoolExecutor(max_workers=1) as pool:
        pool.submit(release.wait)
        job = run_home(NS(world_path=world), rig.facade._manual_collision,
                       rig.facade._manual_feedback, goal,
                       {'dt_s': .01, 'command_slew_per_s': [.05, 1., .3, .3]},
                       sent.append, lambda: {}, pool=pool)
        try:
            for _ in range(3):
                next(job)
            assert not sent
            job.close()
        finally:
            release.set()
        pool.submit(lambda: None).result()
        assert not sent


def test_straight_home_keeps_proven_sibling_and_reports_blocked_interval(capsys):
    from elesim_pilot.robot.arm.timed_home import certify_straight
    checked = []
    def check(a, b):
        checked.append((a[0], b[0]))
        if b[0] == 1. and b[0]-a[0] > .25:
            raise ValueError('clearance could not be certified within budget')
    certify_straight(check, np.zeros(4), np.ones(4))
    assert checked == [(0., 1.), (0., .5), (.5, 1.), (.5, .75), (.75, 1.)]
    assert '[0.50000, 1.00000] bisected' in capsys.readouterr().out


def test_straight_home_rejects_midpoint_collision_without_subdivision():
    from elesim_pilot.robot.arm.manual_collision import ArmClearanceViolation
    from elesim_pilot.robot.arm.timed_home import certify_straight
    calls = []
    def check(a, b):
        calls.append(a)
        raise ArmClearanceViolation('self collision', (a+b)/2)
    with pytest.raises(ArmClearanceViolation):
        certify_straight(check, np.zeros(4), np.ones(4))
    assert len(calls) == 1


def test_scan_home_recertifies_after_confirmed_stop(rig, tmp_path):
    from elesim_pilot.robot.arm.timed_home import run_home

    world = tmp_path / 'world.yaml'
    world.write_text('{}')
    goal = q_values(rig.service.home_control_goal())
    start = goal + [.002, .06, .01, -.01]
    stopped = (start + goal) / 2
    rig.measure(start.tolist())
    commands, status = [], {}
    guard = rig.facade._manual_collision
    job = run_home(NS(world_path=world), guard, rig.facade._manual_feedback, goal,
                   {'dt_s': .01, 'command_slew_per_s': [.05, 1., .3, .3]},
                   commands.append, lambda: status, observed=guard.geometry)
    next(job)
    next(job)
    old_id = commands[0]['id']
    # Recorded rotation norm was .003106, above the .003 threshold.
    pitch = 2*np.arcsin(.003106/(2*np.sqrt(2)))
    rig.measure(stopped.tolist(), pitch=pitch)
    next(job)
    assert commands[-1] == dict(id=old_id, operation='cancel')
    status.update(id='stale', state='cancelled', reason='operator_cancelled', tick=1)
    next(job)
    assert len(commands) == 2
    status['id'] = old_id
    next(job)
    assert commands[-1]['operation'] == 'cancel'
    # A slow / reset Sim can produce many fresh wall timestamps before the
    # body has spent .20 physical seconds inside the stationarity envelope.
    wall = time.time() + 1.
    for offset, physics in enumerate((5., 5.03, 5.11, 5.05, 5.19, 5.24)):
        rig.measure(stopped.tolist(), pitch=pitch, stamp=wall+offset, sim_time=physics)
        next(job)
        assert commands[-1]['operation'] == 'cancel'
    rig.measure(stopped.tolist(), pitch=pitch, stamp=wall+6., sim_time=5.26)
    next(job)
    next(job)
    resumed = commands[-1]
    assert resumed['operation'] == 'start_home' and resumed['id'] != old_id
    assert resumed['q'][0] == pytest.approx(stopped)
    assert resumed['q'][-1] == pytest.approx(goal)
    rig.measure(goal.tolist(), pitch=pitch)
    status.update(id=resumed['id'], state='completed', tick=len(resumed['q'])-1)
    with pytest.raises(StopIteration):
        next(job)


@pytest.mark.parametrize("after_scan", [False, True])
def test_first_home_certificate_invalidated_before_dispatch(rig, tmp_path, after_scan):
    from elesim_pilot.robot.arm.timed_home import run_home
    world = tmp_path / 'world.yaml'
    world.write_text('{}')
    goal = q_values(rig.service.home_control_goal())
    start = goal + [.002, .06, .01, -.01]
    guard = rig.facade._manual_collision
    rig.measure(start.tolist())
    sent = []
    job = run_home(NS(world_path=world), guard, rig.facade._manual_feedback, goal,
                   dict(dt_s=.01, command_slew_per_s=[.05, 1., .3, .3]),
                   sent.append, dict, observed=guard.geometry if after_scan else None)
    next(job)
    rig.measure(start.tolist(), z=.303)
    next(job)
    next(job)
    assert not sent
    rig.measure(start.tolist(), z=.303, stamp=time.time()+.21)
    next(job)
    next(job)
    assert sent[0]['operation'] == 'start_home'
    job.close()


def test_long_scan_home_keeps_ramps_across_wire_limit(rig, tmp_path):
    from elesim_pilot.robot.arm.timed_home import run_home
    world = tmp_path / 'world.yaml'
    world.write_text('{}')
    goal = q_values(rig.service.home_control_goal())
    start = goal + [.002, .06, .01, -.01]
    guard = rig.facade._manual_collision
    rig.measure(start.tolist())
    sent, report = [], {}
    rate = .004
    job = run_home(NS(world_path=world), guard, rig.facade._manual_feedback, goal,
                   dict(dt_s=.01, command_slew_per_s=[.05, rate, .3, .3]),
                   sent.append, lambda: report, observed=guard.geometry)
    next(job)
    next(job)
    for part in range(3):
        cmd = sent[-1]
        assert cmd['operation'] == 'start_home'
        samples = np.array(cmd['q'])
        steps = abs(np.diff(samples[:, 1]))
        assert len(samples) <= 2401 and steps.max() <= rate*.01/4 + 1e-10
        assert steps[0] < steps.max()*.1 and steps[-1] < steps.max()*.1
        rig.measure(samples[-1].tolist())
        report.update(id=cmd['id'], state='completed', tick=len(samples)-1)
        if part < 2:
            assert not np.allclose(samples[-1], goal)
            next(job)
            # A completed chunk keeps the normal acceleration profile and
            # immediately starts certification without the cancellation dwell.
            next(job)
            assert sent[-1]['id'] != cmd['id']
        else:
            np.testing.assert_allclose(samples[-1], goal)
            with pytest.raises(StopIteration):
                next(job)


def test_twice_interrupted_home_certifies_slide_before_roll(rig, tmp_path, monkeypatch):
    from elesim_pilot.robot.arm.timed_home import run_home
    world = tmp_path / 'world.yaml'
    world.write_text('{}')
    goal = q_values(rig.service.home_control_goal())
    start = goal + [.004, .06, .01, -.01]
    guard = rig.facade._manual_collision
    rig.measure(start.tolist())
    sent, report = [], {}
    job = run_home(NS(world_path=world), guard, rig.facade._manual_feedback, goal,
                   dict(dt_s=.01, command_slew_per_s=[.05, 1., .3, .3]),
                   sent.append, lambda: report, observed=guard.geometry)
    next(job)
    next(job)
    from elesim_pilot.robot.arm import timed_home
    check = timed_home.certify_straight
    angular = []
    def record(checker, a, b, uncertainty):
        if a[0] == b[0] == goal[0] and np.any(a[1:] != b[1:]):
            angular.append(a.copy())
        return check(checker, a, b, uncertainty)
    monkeypatch.setattr(timed_home, 'certify_straight', record)
    for z, checks in ((.303, 0), (.306, 1), (.309, 1), (.320, 2)):
        command = sent[-1]
        assert command['operation'] == 'start_home'
        start = np.array(command['q'][2])
        rig.measure(start.tolist(), z=z)
        next(job)
        assert sent[-1] == dict(operation='cancel', id=command['id'])
        report.update(id=command['id'], state='cancelled', reason='operator_cancelled', tick=2)
        next(job)
        rig.measure(start.tolist(), z=z, stamp=time.time()+.21)
        next(job)
        next(job)
        assert len(angular) == checks
    final = np.array(sent[-1]['q'])
    retracted = np.flatnonzero(np.isclose(final[:,0], goal[0], atol=1e-10, rtol=0))[0]
    assert retracted > 0
    assert np.allclose(final[:retracted+1, 1:], start[1:])
    assert np.allclose(final[retracted:, 0], goal[0])
    assert np.allclose(final[-1], goal)
    job.close()

def test_timed_home_stale_base_stops_and_recovers_after_fresh_feedback(rig, tmp_path):
    from elesim_pilot.robot.arm.timed_home import run_home
    world = tmp_path/'world.yaml'
    world.write_text('{}')
    goal = q_values(rig.service.home_control_goal())
    start = goal + [.002, .06, .01, -.01]
    rig.measure(start.tolist())
    commands, report = [], {}
    job = run_home(NS(world_path=world), rig.facade._manual_collision, rig.facade._manual_feedback,
                   goal, dict(dt_s=.01, command_slew_per_s=[.05, 1., .3, .3]),
                   commands.append, lambda: report)
    next(job)
    next(job)
    first = commands[-1]
    rig.connection.trajectory_telemetry['measurement_time_s'] += .36
    next(job)
    assert commands[-1] == dict(id=first['id'], operation='cancel')
    report.update(id=first['id'], state='cancelled', reason='operator_cancelled', tick=0)
    next(job)
    stamp = time.time()
    rig.measure(start.tolist(), stamp=stamp)
    next(job)
    rig.measure(start.tolist(), stamp=stamp+.21)
    next(job)
    next(job)
    assert commands[-1]['operation'] == 'start_home' and commands[-1]['id'] != first['id']
    job.close()

@pytest.mark.parametrize('changed', ['joint', 'base'])
def test_home_checks_the_exact_pair_used_by_mobile(rig, changed):
    from elesim_pilot.arm_trajectory import StaleArmMeasurement
    q = [-.12, 0., -.59, .59]
    rig.measure(q, stamp=10.)
    pair = dict(joint=dict(stamp=10.), base=dict(stamp=10.))
    host, measured, _, _ = rig.facade._manual_feedback(pair)
    assert host.go2_base_timestamp_s == 10.
    assert measured == pytest.approx(q)
    pair[changed]['stamp'] -= .1
    with pytest.raises(StaleArmMeasurement, match='changed during pairing'):
        rig.facade._manual_feedback(pair)


@pytest.mark.parametrize('spare_available', [True, False])
def test_scan_home_drift_uses_only_proved_clearance(rig, tmp_path, monkeypatch, spare_available):
    from elesim_pilot.reconstruction.scan_collision import ScanCollision
    from elesim_pilot.robot.arm.timed_home import run_home

    world = tmp_path / 'world.yaml'
    world.write_text('{}')
    goal = q_values(rig.service.home_control_goal())
    start = goal + [.002, .06, .01, -.01]
    guard = rig.facade._manual_collision
    original = ScanCollision.certify_segment

    geo = guard.geometry
    reach = max(np.linalg.norm(geo._centers(guard.bounds.mean(axis=1)), axis=1)
                + geo._lipschitz @ (np.ptp(guard.bounds, axis=1)/2) + geo._tracking_margin)
    ordinary_margin = geo.margin_m + .002 + .003*reach

    def near_surface(checker, left, right):
        if not spare_available and checker.margin_m > ordinary_margin + .005:
            return {'accepted': False, 'reason': 'observed obstacle'}
        return original(checker, left, right)

    monkeypatch.setattr(ScanCollision, 'certify_segment', near_surface)
    rig.measure(start.tolist())
    sent = []
    job = run_home(NS(world_path=world), guard, rig.facade._manual_feedback, goal,
                   dict(dt_s=.01, command_slew_per_s=[.05, 1., .3, .3]),
                   sent.append, dict, observed=guard.geometry)
    next(job)
    # Frame moves before dispatch, then in individually admissible increments.
    for millimeters in range(1, 15):
        rig.measure(start.tolist(), z=.30 + millimeters*.001)
        next(job)
        if sent[-1]['operation'] == 'cancel':
            break
    assert sent[0]['operation'] == 'start_home'
    assert sent[-1] == dict(id=sent[0]['id'], operation='cancel')
    # A tight scene uses the original 2 mm. In an open scene the original
    # 10 mm proof plus the ordinary 2 mm envelope still has a finite boundary.
    assert millimeters in ((11, 12, 13) if spare_available else (2, 3))
    job.close()


def test_manual_sweep_shares_fk_for_body_and_self_checks(checker, monkeypatch):
    arm = checker.geometry.arm
    q = np.array([-.12, 0., 0., 0.])
    expected = arm.pair_clearances(q)
    monkeypatch.setattr(arm, '_cache', {})
    calls = []
    original = arm.link_poses

    def record(pose):
        calls.append(pose.copy())
        return original(pose)

    monkeypatch.setattr(arm, 'link_poses', record)
    world = np.eye(4)
    world[2, 3] = 1.
    checker.require_path(q, q, world)
    assert len(calls) == 1
    np.testing.assert_array_equal(arm.pair_clearances(q), expected)


def test_prepared_home_rechecks_frame_before_dispatch(rig, tmp_path):
    from elesim_pilot.robot.arm.timed_home import prepare_home_proofs, run_home
    world = tmp_path / 'world.yaml'
    world.write_text('{}')
    goal = q_values(rig.service.home_control_goal())
    start = goal + [.002, .06, .01, -.01]
    guard = rig.facade._manual_collision
    rig.measure(start.tolist())
    profile = dict(dt_s=.01, command_slew_per_s=[.05, 1., .3, .3])
    planner = NS(world_path=world)
    proofs = prepare_home_proofs(planner, guard, rig.facade._manual_feedback(), goal, profile, guard.geometry)
    assert proofs
    sent = []
    job = run_home(planner, guard, rig.facade._manual_feedback, goal, profile,
                   sent.append, dict, observed=guard.geometry, proofs=proofs)
    next(job)
    rig.measure(start.tolist(), z=.31)
    next(job)
    assert not sent
    job.close()


def test_mounted_feedback_and_report_are_scoped_to_robot_route(rig, checker, manual_library, monkeypatch):
    from elesim_pilot.robot.arm.predicted_manual import PredictedManualCollision, ServoProfile

    rig.facade._predicted_manual = PredictedManualCollision(
        checker, ServoProfile(rig.service.control_mapping()), manual_library)
    rig.select_robot()
    raw = rig.connection.trajectory_telemetry
    raw.update(q_source='measured', go2_pose_source='measured')
    rig.measure([-.039, 0., .37, -.545])
    assert rig.roll(.001)['ok']
    assert len(rig.messages) == 1
    report = rig.facade.arm_trajectory['manual_clearance']
    assert report['state'] == 'CLEAR' and report['elapsed_ms'] > 0
    rig.measure([0., .0037602, -.26108487, -.59783026], z=.32)
    assert not rig.call('home_controls')['ok']
    assert rig.facade.arm_trajectory['manual_clearance']['pair'] == 'housing / gripper_claw_right'
    assert rig.facade.arm_trajectory['manual_clearance']['state'] == 'MARGIN'
    rig.measure([-.01, 0., 0., 0.])
    for source in ('last_valid', 'configured_default', 'unavailable', None):
        raw.update(go2_pose_source=source)
        assert not rig.call('home_controls')['ok']
        assert rig.facade.arm_trajectory['manual_clearance']['cause'] == 'INPUT'
        assert rig.facade.arm_trajectory['manual_clearance']['action'] == 'button'
    raw.update(go2_pose_source='measured')
    rig.connection.telemetry_received_at -= 1
    assert not rig.call('home_controls')['ok']
    rig.measure([-.01, 0., 0., 0.])
    monkeypatch.setattr('elesim_pilot.main.BUDGET_S', 0.)
    assert not rig.call('home_controls')['ok']
    assert rig.facade.arm_trajectory['manual_clearance']['cause'] == 'TIMEOUT'
    assert len(rig.messages) == 1
    rig.connection.lease_id = 'other'
    assert 'manual_clearance' not in rig.facade.arm_trajectory


def test_manual_library_failure_never_falls_back_to_sim(rig, tmp_path):
    rig.select_robot()
    rig.facade._configure_manual_checker(tmp_path/'missing.so')
    rig.measure([-.01, 0., 0., 0.])
    assert not rig.call('home_controls')['ok']
    assert not rig.messages
    report = rig.facade.arm_trajectory['manual_clearance']
    assert report['state'] == 'UNRESOLVED' and 'missing.so' in report['reason']


@pytest.mark.parametrize('action', ['home_controls', 'extend_arm_controls', 'slider'])
@pytest.mark.parametrize('loss', ['missing', 'ambiguous', 'sim', 'boot', 'lease', 'selection', 'mount'])
def test_robot_route_loss_never_uses_sim_or_cached_measurement(rig, manual_library, action, loss):
    rig.select_robot()
    rig.facade._configure_manual_checker(manual_library)
    rig.measure([-.01, 0., 0., 0.])
    c = rig.connection
    if loss == 'missing':
        c.endpoints.clear()
    elif loss == 'ambiguous':
        c.endpoints.append(dict(c.endpoints[0]))
    elif loss == 'sim':
        c.endpoints[0] = dict(c.endpoints[0], role='sim')
    elif loss == 'boot':
        c.endpoints[0]['instance_id'] = 'new'
    elif loss == 'lease':
        c.lease_id = 'new'
    elif loss == 'selection':
        c.desired_target = 'other'
    else:
        rig.service._go2_arm_mount = None
    response = rig.roll(.01) if action == 'slider' else rig.call(action)
    assert not response['ok'] and ('mount' if loss == 'mount' else 'route') in response['error']
    assert not rig.messages and rig.facade._home_return is None
    assert rig.client.last_commanded_q is None


@pytest.mark.parametrize('failure', ['abi', 'geometry'])
def test_robot_checker_incompatible_inputs_block_send(rig, monkeypatch, tmp_path, manual_library, failure):
    rig.select_robot()
    rig.measure([-.01, 0., 0., 0.])
    if failure == 'abi':
        monkeypatch.setattr('elesim_pilot.robot.arm.predicted_manual.ct.CDLL', lambda path: NS())
        expected = 'manual_sweep_v4'
    else:
        (tmp_path/'robot.yml').write_bytes((MODEL/'robot.yml').read_bytes())
        (tmp_path/'metadata.json').write_text('{}')
        monkeypatch.setattr(rig.facade._manual_collision.geometry.arm, 'model_dir', tmp_path)
        expected = 'no mounted geometry'
    rig.facade._configure_manual_checker(manual_library)
    assert not rig.call('extend_arm_controls')['ok']
    report = rig.facade.arm_trajectory['manual_clearance']
    assert report['cause'] == 'CHECKER' and expected in report['reason']
    assert not rig.messages


@pytest.mark.parametrize('action', ['home_controls', 'extend_arm_controls', 'slider'])
def test_manual_budget_includes_admission_before_dds_send(rig, manual_library, action, monkeypatch):
    rig.select_robot()
    rig.facade._configure_manual_checker(manual_library)
    now = [time.monotonic()]
    monkeypatch.setattr(time, 'monotonic', lambda: now[0])
    rig.measure([-.01, 0., 0., 0.])
    def delayed_guard(payload):
        now[0] += .011
        return True
    rig.connection.motion_guard = delayed_guard
    result = rig.roll(.01) if action == 'slider' else rig.call(action)
    assert not result['ok'] and 'expired before DDS send' in result['error']
    report = rig.facade.arm_trajectory['manual_clearance']
    assert report['state'] == 'UNRESOLVED' and report['cause'] == 'TIMEOUT'
    assert report['elapsed_ms'] >= 10
    assert not rig.messages and rig.client.last_commanded_q is None


def test_manual_dispatch_error_preserves_previous_send_and_clearance(rig, manual_library):
    rig.select_robot()
    rig.facade._configure_manual_checker(manual_library)
    rig.measure([-.01, 0., 0., 0.])
    assert rig.roll(.01)['ok']
    prior = rig.connection.arm_command_status()['sent']
    def unavailable(*args, **kwargs):
        raise RuntimeError('DDS write failed')
    rig.connection._active_endpoint.send = unavailable
    result = rig.call('home_controls')
    assert not result['ok'] and 'DDS write failed' in result['error']
    report = rig.facade.arm_trajectory['manual_clearance']
    assert report['state'] == 'CLEAR' and report['cause'] == 'DISPATCH'
    assert report['reason'] == 'DDS write failed'
    assert rig.connection.arm_command_status()['sent'] == prior
    assert len(rig.messages) == 1


@pytest.mark.parametrize("sign", [-1, 1])
@pytest.mark.parametrize("robot", [False, True])
def test_wide_roll_slider(rig, sign, robot, manual_library):
    if robot:
        rig.select_robot()
        rig.facade._configure_manual_checker(manual_library)
    rig.measure([-.1, sign * 3., 0., 0.])
    result = rig.call("apply_partial_control_u", {"roll": 180. + sign * 360.})
    assert result["ok"], result
    assert rig.messages[-1]["q"] == pytest.approx([-.1, sign * np.pi, 0., 0.])
