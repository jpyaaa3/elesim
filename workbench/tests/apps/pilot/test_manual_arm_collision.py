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

    def measure(q, *, z=.30, pitch=0):
        stamp = time.time()
        client.accept_telemetry(dict(q=q, claw_closed=False, go2_base_timestamp_s=stamp,
                                go2_base_rpy=[0, pitch, 0], go2_base_pos=[0, 0, z],
                                go2_base_lin_vel_body=[0]*3, go2_base_ang_vel=[0]*3))
        connection.trajectory_telemetry['measurement_time_s'] = stamp
        connection.telemetry_received_at = time.monotonic()
        service.state.set_q(*q)

    def call(name, *args):
        return operator.handle(dict(request_id='manual', operation='service_call', name=name, args=args))

    def roll(goal):
        actual = client.q_to_control_u(linear_m=-.1, roll_rad=goal, theta1_rad=0., theta2_rad=0.)
        return call('apply_partial_control_u', {'roll': service._actual_to_display_u(actual).u_roll})

    return NS(facade=facade, measure=measure, call=call, roll=roll, messages=messages, service=service,
              connection=connection, client=client)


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


def test_home_commands_zero_roll_and_blocks_on_body_collision(rig):
    rig.measure([-.039, 0., .357, -.545])
    response = rig.call('home_controls')
    assert not response['ok'] and 'Go2 body' in response['error']
    assert not rig.messages
    goal = q_values(rig.service._control_goal(u_linear=240, u_roll=180, u_s1=10, u_s2=10))
    assert goal[1] != 0.  # This installation has a calibrated roll slider.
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
    assert not rig.roll(.5)['ok']
    rig.connection.lease_id = 'replacement'
    rig.facade.tick_home()
    assert rig.facade._home_return is None and not rig.messages


def test_old_measurement_cannot_start_move(rig):
    rig.measure([-.12, 0, -.59, .59])
    rig.connection.telemetry_received_at -= 1.
    assert not rig.call('home_controls')['ok']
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
        return points
    monkeypatch.setattr(ArmTrajectory, 'resident_available', property(lambda _: True))
    monkeypatch.setattr(rig.facade._arm_trajectory, 'resident_home_path', plan)
    rig.measure(start.tolist())
    assert rig.call('home_controls')['ok']
    for _ in range(300):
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


@pytest.mark.parametrize("after_scan", [False, True])
def test_timed_home_sends_one_path_and_requires_measured_completion(rig,tmp_path,after_scan):
    from elesim_pilot.robot.arm.timed_home import run_home
    world=tmp_path/'world.yaml'
    world.write_text('{}')
    goal=q_values(rig.service.home_control_goal())
    start=goal+[.002,.06,.01,-.01]
    rig.measure(start.tolist())
    sent=[];report={}
    observed = rig.facade._manual_collision.geometry if after_scan else None
    job=run_home(NS(world_path=world),rig.facade._manual_collision,rig.facade._manual_feedback,
        goal,{'dt_s':.01,'command_slew_per_s':[.05,1.,.3,.3]},sent.append,lambda:report,observed=observed)
    next(job)
    assert sent==[]
    next(job)
    assert [x['operation'] for x in sent]==['start_home']
    samples=np.array(sent[0]['q'])
    assert np.all(abs(np.diff(samples,axis=0))<=[.000501,.010001,.003001,.003001])
    if after_scan:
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
