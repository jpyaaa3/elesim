"""Walk normally, finish leg leveling, then admit the measured arrival."""
from types import SimpleNamespace as NS
import numpy as np
import pytest

from elesim_pilot.mobile_manipulation.base_executor import BaseExecutor
from elesim_pilot.mobile_manipulation.contracts import BaseGoal,Settings
from elesim_pilot.mobile_manipulation.feedback import Feedback
from elesim_pilot.mobile_manipulation.runtime import SimPorts


def executor():
    now=[0.]
    e=BaseExecutor(Settings(),lambda:now[0])
    goal=BaseGoal(np.zeros(3),np.zeros((1,3)),np.zeros(4),dict(kind='grasp',target_reach_m=.5))
    e.start(goal,[.2,0,0],1)
    return e,now


def step(e,pose,*,ready=False,speed=0.,free=True):
    return e.step(pose,speed,0.,lambda *a:free,posture_ready=ready)


@pytest.mark.parametrize('fault',['','MPC fault'])
def test_normal_walking_tilt_is_not_a_task_failure_but_controller_fault_is(fault):
    p=SimPorts.__new__(SimPorts)
    p.operation = None
    p.connection=NS(state_sink=NS(get_state=lambda:NS(connected=True,torque_enabled=True,
        claw_closed=False,safety_fault='',reply_ok=True)))
    p.simulation_status=lambda:NS(paused=False)
    p.route=lambda:('sim','boot','lease');p.s=Settings();p.model=None
    base=dict(rpy=np.array([.12,-.10,0.]))
    p.feedback=NS(snapshot=lambda *a:dict(base=base),bases=[base])
    p._latest={'go2_controller_fault':fault}
    if fault:
        with pytest.raises(RuntimeError,match='MPC fault'):p.guard()
    else:p.guard()


def test_stop_waits_for_leveling_without_reissuing_walk_during_body_shift():
    e,now=executor()
    v,done=step(e,[.006,0,0],speed=.08)
    assert not v.any() and not done and e.stage=='braking'
    # Measured pose moves while the legs level the body. No new base motion
    # may compete with that position-control transition.
    now[0]=2.
    v,done=step(e,[.02,0,0],ready=False,free=False)
    assert not v.any() and not done and e.stage=='braking'
    now[0]=3.;step(e,[.002,0,0],ready=True)
    now[0]=3.6;v,done=step(e,[.002,0,0],ready=True)
    assert not v.any() and done and e.stage=='completed'


@pytest.mark.parametrize('pose',[[.006,0,0],[0,0,.01]])
def test_after_leveling_actual_grasp_error_still_requires_a_checked_correction(pose):
    e,now=executor()
    step(e,pose)
    # A stopped pose within ordinary walking tolerance still needs a
    # swept-checked planted trim when the grasp tolerance is tighter.
    with pytest.raises(RuntimeError,match='no longer observed free'):
        step(e,pose,ready=True,free=False)
    v,done=step(e,pose,ready=True)
    assert v.any() and not done and e.stage=='trim'
    # A correction is not success until another measured stop and settling.
    assert not step(e,[.001,0,0],ready=True,speed=.018)[1]
    now[0]=1.
    assert not step(e,[.001,0,0],ready=True)[1]
    now[0]=1.6
    assert step(e,[.001,0,0],ready=True)[1]


def test_stationary_leveling_has_a_deadline_and_does_not_pass_on_velocity_alone():
    e,now=executor();step(e,[0,0,0])
    now[0]=20.
    assert not step(e,[0,0,0],ready=False)[1]
    now[0]=91.
    with pytest.raises(RuntimeError,match='timeout'):step(e,[0,0,0],ready=False)


def test_settling_requires_a_stable_measured_position():
    e,now=executor();step(e,[0,0,0]);step(e,[0,0,0],ready=True)
    now[0]=.4;step(e,[.0025,0,0],ready=True)
    now[0]=.6
    assert not step(e,[.0025,0,0],ready=True)[1]
    now[0]=1.
    assert step(e,[.0025,0,0],ready=True)[1]


def test_reaching_the_goal_cannot_bypass_actual_footprint_check():
    e,now=executor()
    step(e,[0,0,0],ready=True)
    now[0]=.6
    with pytest.raises(RuntimeError,match='parked footprint'):
        step(e,[0,0,0],ready=True,free=False)


def test_existing_stance_can_trim_without_a_walk_when_inside_its_workspace():
    e,_=executor()
    velocity, done=step(e,[.042,0,0],ready=True)
    assert not done and e.stage=='trim' and velocity[0]==pytest.approx(-.025)


def test_parking_dwell_does_not_advance_if_sim_measurements_stop_advancing():
    e,wall=executor()
    def measured(seconds):
        return e.step([0.,0.,0.],0.,0.,lambda *a:True,posture_ready=True,
                      measurement_time=seconds)[1]
    assert not measured(3.)
    wall[0]=e.s.feedback_timeout_s / 2
    assert not measured(3.)
    assert measured(3.51)


@pytest.mark.parametrize('stage,tilt,ready',[
    ('walk',0.,False),('to_stand',0.,False),('unknown',0.,False),
    ('stand',.12,False),('stand',.01,True),
])
def test_mobile_passes_actual_stand_and_level_readiness_to_arrival(stage,tilt,ready):
    p=SimPorts.__new__(SimPorts);p.s=Settings();p.clock=lambda:0.;p._summary={}
    p.route=lambda:('sim','boot','lease');home=np.array([-.12,0.,-.59,.59])
    from elesim_pilot.mobile_manipulation.local_map import LocalMap
    p.grid = LocalMap(.02, assume_flat_floor=True)
    p.grid.recenter([0., 0.])
    p.footprint = np.zeros((1, 2))
    p.model=NS(meta=dict(home=home))
    p.feedback=NS(snapshot=lambda *a:dict(pose=np.zeros(3),joint=dict(q=home),
        base=dict(velocity=np.zeros(3),angular=np.zeros(3),rpy=np.array([tilt,0.,0.]),locomotion_stage=stage)))
    checked=[]
    def sample(*args,**kwargs):checked.append(kwargs['posture_ready']);return np.zeros(3),False
    p.operation=dict(phase='move_grasp',started=0.,grant=None,ownership=None,
        executor=NS(step=sample,stage='leveling'))
    p._send=lambda *a,**kw:None
    p.poll(p.operation)
    assert checked==[ready]


def test_missing_stage_cannot_reuse_a_preceding_standing_claim():
    feedback=Feedback(lambda:0.)
    payload=dict(q=[0.,0.,0.,0.],q_source='simulated',measurement_time_s=1.,measurement_monotonic_s=1.,
        go2_base_pos=[0.,0.,.3],go2_base_rpy=[0.,0.,0.],go2_base_timestamp_s=1.,go2_locomotion_stage='stand')
    feedback.accept(payload,('sim','boot'))
    assert feedback.snapshot(('sim','boot'))['base']['locomotion_stage']=='stand'
    payload.update(measurement_time_s=2.,measurement_monotonic_s=2.,go2_base_timestamp_s=2.)
    payload.pop('go2_locomotion_stage')
    feedback.accept(payload,('sim','boot'))
    assert feedback.snapshot(('sim','boot'))['base']['locomotion_stage']=='unknown'


def test_blocked_diagonal_grasp_uses_two_independently_checked_legs():
    e, now = executor()
    a = np.array([.387807, -.191181, -.509155])
    b = np.array([.442426, -.167523, .058466])
    e.goal.path[0] = b
    e.approach_axis = (b[:2]-a[:2])/np.linalg.norm(b[:2]-a[:2])
    pivot = np.r_[a[:2], b[2]]
    segments = []
    def clear(start, end):
        segments.append((start.copy(), end.copy()))
        return not (np.allclose(start, a) and np.allclose(end, b))
    cmd, done = e.step(a, .02, 0., clear, posture_ready=False)
    assert not done and not cmd.any() and e.stage == 'brake_before_turn'
    assert not e.step(a, 0., 0., clear, posture_ready=True)[0].any()
    now[0] += e.s.settle_s + .01
    np.testing.assert_allclose(segments[-2:], [[a, pivot], [pivot, b]])
    cmd, done = e.step(a, 0., 0., clear, posture_ready=True)
    assert not done and np.array_equal(cmd[:2], [0., 0.]) and cmd[2] > 0.
    with pytest.raises(RuntimeError, match='no longer observed free'):
        e.step(a, 0., 0., lambda *_:False, posture_ready=True)
    cmd, done = e.step(pivot, 0., 0., clear, posture_ready=True)
    assert not done and e.stage == 'approach' and np.linalg.norm(cmd[:2]) > 0.


def test_interrupted_planted_trim_rechecks_settled_stance_once():
    e, _ = executor()
    step(e,[.03,0,0],ready=True)
    cmd,done=step(e,[.028,0,0],ready=False)
    assert not cmd.any() and not done and e.stage=='braking'
    cmd,done=step(e,[.025,0,0],ready=True)
    assert cmd[0]<0 and not done and e.stage=='trim'
    with pytest.raises(RuntimeError,match='left standing posture'):
        step(e,[.024,0,0],ready=False)


def test_recorded_long_grasp_approach_aligns_before_travel():
    e, _ = executor()
    start = [.0493, .3063, .8380]
    e.goal.path[0] = [.41195, -.03531, -.20917]
    cmd, done = step(e, start, ready=True)
    assert not done and not cmd.any() and e.stage == 'turn_before_translation'
    cmd, done = step(e, start, ready=True)
    assert np.array_equal(cmd[:2], [0., 0.]) and cmd[2] < 0.


@pytest.mark.parametrize('blocked_leg', [None, 0, 1])
def test_heading_limited_see_walk_turns_only_on_two_certified_legs(blocked_leg):
    start = np.array([-.00405, .00072, .00026])
    end = np.array([.07856, -.37790, -.76017])
    pivot = np.r_[start[:2], end[2]]
    goal = BaseGoal(end, [start, end], np.zeros(4), dict(kind='observation'))
    certified = []
    def clear(a, b):
        certified.append([a.copy(), b.copy()])
        return len(certified) - 1 != blocked_leg
    e = BaseExecutor(Settings(), lambda: 0.)
    e.start(goal, start, 2, park=True, camera_alignment=True, turn_path_free=clear)
    np.testing.assert_allclose(certified[0], [start, pivot])
    if blocked_leg != 0:
        np.testing.assert_allclose(certified[1], [pivot, end])
    if blocked_leg is not None:
        assert e.stage == 'approach'
        return
    assert e.stage == 'turn_before_translation'
    cmd, done = e.step(start, 0., 0., lambda *_: True, posture_ready=True)
    assert not done and np.array_equal(cmd[:2], [0., 0.]) and cmd[2] < 0.
    with pytest.raises(RuntimeError, match='no longer observed free'):
        e.step(start, 0., 0., lambda *_: False, posture_ready=True)
    cmd, done = e.step(pivot, 0., 0., lambda *_: True, posture_ready=True)
    assert not done and e.stage == 'approach' and np.linalg.norm(cmd[:2]) > 0.


@pytest.mark.parametrize('direction,stage', [(1, 'braking'), (-1, 'approach')])
def test_camera_brakes_when_diagonal_coast_enters_planted_reach(direction, stage):
    goal = np.array([.025558, .209826, .949482])
    pose = np.array([.076523, .227223, .965072])
    start = goal + [.25, 0., 0.]
    velocity = direction * np.array([-.059608, .015217])
    e = BaseExecutor(Settings(), lambda: 0.)
    e.start(BaseGoal(goal, [start, goal], np.zeros(4), dict(kind='observation')),
            start, 2, park=True, camera_alignment=True)
    cmd, done = e.step(pose, np.linalg.norm(velocity), 0., lambda *_: True,
                       posture_ready=False, body_velocity=velocity)
    assert e.stage == stage and not done
    if direction == 1:
        assert not cmd.any() and e.brake_event['reason'] == 'camera_coast'


@pytest.mark.parametrize('coast_clear', [True, False])
def test_recorded_camera_approach_keeps_full_collision_sweep_during_velocity_spike(coast_clear):
    goal = np.array([.04164915, .26008553, -.12477991])
    pose = np.array([.01599210, .17993054, -.09593693])
    coast = np.array([.07341080, .22950137, pose[2]])
    c, s = np.cos(pose[2]), np.sin(pose[2])
    velocity = np.array([[c, s], [-s, c]]) @ ((coast[:2] - pose[:2]) / .30)
    start = np.zeros(3)
    e = BaseExecutor(Settings(), lambda: 0.)
    e.start(BaseGoal(goal, [start, goal], np.zeros(4), dict(kind='observation')),
            start, 2, park=True, camera_alignment=True)
    def clear(a, b):
        return coast_clear or not np.allclose(b, coast)
    cmd, done = e.step(pose, np.linalg.norm(velocity), 0., clear,
                       posture_ready=False, body_velocity=velocity)
    assert not done
    if coast_clear:
        assert e.stage == 'approach' and np.linalg.norm(cmd[:2]) > 0.
    else:
        assert e.stage == 'braking' and e.brake_event['reason'] == 'coast_blocked'
        np.testing.assert_array_equal(cmd, np.zeros(3))


def test_planted_view_uses_remaining_optical_room_before_settling():
    now = [0.]
    e = BaseExecutor(Settings(), lambda: now[0])
    goal = np.array([.043, 0., 0.])
    e.start(BaseGoal(goal, [np.zeros(3), goal], np.zeros(4),
                     dict(kind='observation', planted_only=True, optical_room=(.0027, .018, .6))),
            np.zeros(3), 2, park=True)
    for pose in (goal - [.006, 0., 0.], goal - [0., 0., .008]):
        cmd, done = e.step(pose, 0., 0., lambda *_: True, posture_ready=True)
        assert not done and np.linalg.norm(cmd) > 0.
    cmd, done = e.step(goal, 0., 0., lambda *_: True, posture_ready=True)
    assert not done and not np.any(cmd)
    now[0] += e.s.settle_s
    assert e.step(goal, 0., 0., lambda *_: True, posture_ready=True)[1]


def test_home_gait_requires_grasp_and_a_reserved_single_axis_corridor():
    from types import SimpleNamespace
    from elesim_pilot.mobile_manipulation.base_executor import BaseExecutor

    executor = BaseExecutor(None, None)
    start = np.zeros(3)
    executor.grasp = True
    executor.stage = 'approach'
    executor.active = True
    executor.index = 1
    executor.goal = SimpleNamespace(pose=np.array([0., -.8, 0.]),path=[start,start])
    assert executor.home_gait_request(start,[0,-.1,0],lambda *_:True)=='right'
    assert executor.home_gait_request(start,[0,-.1,0],lambda *_:False)=='brake'
    executor.goal.pose[:2] = [.2,-.8]
    assert executor.home_gait_request(start,[0,-.1,0],lambda *_:True)=='brake'
    executor.stage = 'turn_before_translation'
    executor.goal.pose[2] = 1.2
    assert executor.home_gait_request(start,[0,0,.2],lambda *_:True)=='ccw'
    executor.grasp = False
    assert executor.home_gait_request(start,[0,0,.2],lambda *_:True)=='brake'


def test_camera_approach_uses_physics_time_for_progress_and_wall_time_for_stale_clock():
    now = [0.]
    executor = BaseExecutor(Settings(), lambda: now[0])
    start = np.zeros(3)
    target = np.array([.4, 0., 0.])
    executor.start(BaseGoal(target, [start, target], np.zeros(4), dict(kind='observation')),
                   start, 1, park=True, camera_alignment=True)
    def tick(stamp):
        return executor.step(start, 0., 0., lambda *_: True, posture_ready=False,
                             measurement_time=stamp)
    tick(0.)
    now[0] = 10.2
    assert tick(1.5)[0][0] > 0.
    now[0] += executor.s.feedback_timeout_s + .01
    with pytest.raises(RuntimeError, match='measurement clock stalled'):
        tick(1.5)


def test_diagonal_parking_checks_both_corridors_and_preserves_d100_trim():
    from types import SimpleNamespace
    from elesim_pilot.mobile_manipulation.base_executor import BaseExecutor
    from elesim_protocol.messages import DIAGONAL_VELOCITIES

    start = np.zeros(3)
    executor = BaseExecutor(None, None)
    executor.grasp = executor.active = True
    executor.index = 1
    executor.stage = "approach"
    for mode, (vx, vy) in DIAGONAL_VELOCITIES.items():
        executor.goal = SimpleNamespace(pose=np.array([2*vx, 2.5*vy, 0.]), path=[start,start])
        velocity = [vx, vy, 0.]
        request = executor.home_gait_request
        assert request(start, velocity, lambda *_: True) == 'brake'
        edges = []
        assert request(start, velocity, lambda a,b: edges.append((a,b)) is None, diagonal=True) == mode
        assert len(edges) == 2
        np.testing.assert_allclose(edges[0][1], [2*vx,2*vy,0])
        np.testing.assert_equal(edges[0][1], edges[1][0])
        np.testing.assert_allclose(edges[1][1], executor.goal.pose)
        for blocked in (0, 1):
            def clear(a, b):
                return not np.array_equal(a, edges[blocked][0])
            assert request(start, velocity, clear, diagonal=True) == 'brake', (mode, blocked)
    executor.goal.pose[:] = [.395294,-.242593,0.]
    assert request(start,[.05,-.03,0.],lambda *_: True,diagonal=True) == 'brake'


def test_short_side_step_requires_local_cutoff_and_checked_corridor():
    e,_ = executor()
    e.stage = 'approach'
    e.lateral_entry = np.array([0., -.334, 0.])
    def request(enabled, clear):
        return e.home_gait_request(np.zeros(3), [0., -.08, 0.], lambda *args:clear,
                                   diagonal=True, local_brake=enabled)
    assert request(False, True) == 'brake'
    assert request(True, False) == 'brake'
    assert request(True, True) == 'right'
    np.testing.assert_allclose(e.gait_brake_circle, [0., 0., .0335])


def test_short_diagonal_certifies_both_legs_before_local_cutoff():
    e,_ = executor()
    e.stage = 'approach'
    e.lateral_entry = np.array([.4, -.175, 0.])
    pose = np.zeros(3)
    velocity = [.08, -.035, 0.]
    checks = []
    def clear(a, b):
        checks.append((a.copy(), b.copy()))
        return True
    assert e.home_gait_request(pose, velocity, clear, diagonal=True) == 'brake'
    assert e.home_gait_request(pose, velocity, clear, diagonal=True, local_brake=True) == 'forward_right'
    assert len(checks) == 2
    assert e.gait_brake_circle[2] == pytest.approx(.49*np.hypot(.8,.35)-.245)


@pytest.mark.parametrize('route_free', [False, True])
def test_moving_grasp_pivot_brakes_then_certifies_from_settled_xy(route_free):
    from elesim_pilot.mobile_manipulation.base_executor import RestartClearanceMiss
    e, now = executor()
    goal = [.43759, -.132, -.02172]
    e.goal.path[0] = goal
    pose = np.array([.275, .0302, .15734])
    # Exercise the fallback to a pivot when the diagonal is obstructed.
    def free(a, b):
        return np.allclose(a[:2], b[:2]) or abs(a[2] - b[2]) < 1e-6
    cmd, done = e.step(pose, .113, .08, free, posture_ready=False)
    assert e.stage == 'brake_before_turn' and not done and not cmd.any()
    slid = pose + [.028, -.004, 0.]
    cmd, _ = e.step(slid, .11, .06, free, posture_ready=False)
    assert not cmd.any()
    now[0] += 1.
    assert not e.step(slid, .0, .0, free, posture_ready=True)[0].any()
    now[0] += e.s.settle_s + .01
    checked = []
    def check(a, b):
        checked.append((a.copy(), b.copy()))
        return route_free
    if route_free:
        cmd, _ = e.step(slid, .0, .0, check, posture_ready=True)
        assert cmd[2] < 0. and not cmd[:2].any()
        np.testing.assert_allclose(checked[1][1], goal)
    else:
        with pytest.raises(RestartClearanceMiss):
            e.step(slid, .0, .0, check, posture_ready=True)
    np.testing.assert_allclose(checked[0][0], slid)
