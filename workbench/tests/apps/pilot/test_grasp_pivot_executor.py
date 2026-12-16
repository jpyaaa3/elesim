import numpy as np
import pytest

from elesim_pilot.mobile_manipulation.base_executor import BaseExecutor, ParkingMiss
from elesim_pilot.mobile_manipulation.contracts import BaseGoal, Settings


START = np.array([.07438, .302819, .851131])
GOAL = np.array([.41318115, -.04200845, -.19607733])
PIVOT = np.r_[START[:2], GOAL[2]]


def controller(*, marker=True, clear=lambda a,b:True, start=START):
    clock = [0.]
    ex = BaseExecutor(Settings(), lambda: clock[0])
    report = dict(kind='grasp', target_reach_m=.5)
    if marker:
        report['grasp_pivot_pose'] = PIVOT.tolist()
    ex.start(BaseGoal(GOAL, [START,GOAL], np.zeros(4), report), start, 1, turn_path_free=clear)
    return ex,clock


def tick(ex, pose, clear=lambda a,b:True):
    return ex.step(np.asarray(pose),.05,.05,clear,posture_ready=False)


def test_run5_measured_sequence_reaches_its_independently_timed_translation():
    # Measured UI feedback, in wall seconds, through the original 90s abort.
    frames = [(0., START), (9.804,[.067650,.275689,.683022]),
              (21.168,[.132936,.399222,.456732]), (31.034,[.198949,.472784,.297548]),
              (41.941,[.178606,.454650,.107591]), (50.225,[.147649,.372836,-.070223]),
              (54.853,[.141725,.375854,-.121865]), (63.753,[.186087,.292078,-.146404]),
              (73.073,[.198120,.242462,-.173959]), (79.802,[.206254,.236585,-.129293]),
              (89.714,[.267533,.212656,-.140462])]
    ex,clock = controller()
    for now, pose in frames:
        clock[0] = now
        cmd,done = tick(ex,pose)
        assert not done
        if now < 50.225:
            assert ex.deadline == 90. and ex.stage == 'turn_before_translation'
            assert not cmd[:2].any()
        else:
            assert ex.deadline == pytest.approx(140.225) and ex.stage == 'turn_and_approach'
    clock[0] = 90.1
    tick(ex, frames[-1][1])
    assert ex.grasp_translation_started == pytest.approx(50.225)


@pytest.mark.parametrize('marker,second_leg_clear',[(False,True),(True,False)])
def test_unmarked_or_uncertified_turn_cannot_extend_deadline(marker,second_leg_clear):
    clear=lambda a,b:not np.array_equal(b,GOAL) or second_leg_clear
    ex,clock=controller(marker=marker,clear=clear)
    assert not ex.grasp_turn_admitted
    tick(ex, START)
    clock[0]=4.
    tick(ex,PIVOT)
    assert ex.deadline==90.
    clock[0]=90.01
    with pytest.raises(RuntimeError,match='base approach timeout'):
        tick(ex,PIVOT)


def test_negligible_turn_does_not_grant_two_legs():
    ex,clock=controller(start=PIVOT)
    assert not ex.grasp_turn_admitted
    assert ex.stage=='approach' and ex.deadline==90.


def test_blocked_translation_while_turning_brakes_without_starting_the_second_leg():
    ex, clock = controller()
    tick(ex, START)
    clock[0] = 25.
    command, done = tick(ex, PIVOT, lambda a,b: not np.array_equal(b, GOAL))
    np.testing.assert_array_equal(command, np.zeros(3))
    assert not done and ex.stage == "brake_before_turn"
    assert ex.grasp_translation_started is None and ex.deadline == 90.


def test_measured_pivot_handoff_requires_clear_translation_and_cannot_be_renewed():
    ex,clock=controller()
    tick(ex,START)
    clock[0]=25.
    with pytest.raises(RuntimeError, match='following translation no longer observed free'):
        ex.step(PIVOT, 0., 0., lambda a,b: not np.array_equal(b, GOAL), posture_ready=True)
    assert ex.grasp_translation_started is None and ex.deadline==90.
    tick(ex,PIVOT)
    assert ex.deadline==115.
    # A later heading deviation can trigger the original controller's fallback.
    clock[0]=30.
    ex.step(START, 0., 0., lambda *_: True, posture_ready=True)
    assert ex.stage=='turn_before_translation'
    clock[0]=45.
    tick(ex,PIVOT)
    assert ex.deadline==115.
    clock[0]=115.01
    with pytest.raises(RuntimeError,match='base approach timeout'):
        tick(ex,PIVOT)


def test_stationary_feedback_still_trips_progress_watchdog_in_both_legs():
    ex,clock=controller()
    tick(ex,START)
    clock[0]=10.1
    with pytest.raises(ParkingMiss,match='no measured progress'):
        tick(ex,START)
    ex,clock=controller()
    tick(ex,START)
    clock[0]=20.
    tick(ex,PIVOT)
    clock[0]=30.1
    with pytest.raises(ParkingMiss, match='no measured progress'):
        tick(ex,PIVOT)


def test_certified_grasp_translation_does_not_steer_into_distant_lateral_footfalls():
    ex,clock=controller()
    tick(ex, START)
    clock[0]=5.
    tick(ex, PIVOT)
    body = np.r_[GOAL[:2]-[.30,.20],GOAL[2]]
    c,s = np.cos(body[2]),np.sin(body[2])
    body_to_world = np.array([[c,-s],[s,c]])
    delta = GOAL[:2]-body[:2]
    expected = ex.s.base_speed_mps*delta/np.linalg.norm(delta)
    for side_velocity in (-.17,.17):
        checked = []
        def clear(a,b):
            checked.append((a.copy(),b.copy()))
            return True
        cmd,_ = ex.step(body,.17,0.,clear,posture_ready=False,body_velocity=[0.,side_velocity])
        np.testing.assert_allclose(body_to_world @ cmd[:2], expected)
        assert any(np.array_equal(a,body) and np.array_equal(b,GOAL) for a,b in checked)
        assert any(not np.array_equal(b,GOAL) for _,b in checked)  # measured coast


def test_distant_steering_blends_continuously_at_close_parking_boundary():
    ex,clock=controller()
    tick(ex,START)
    clock[0]=5.
    tick(ex,PIVOT)
    direction = np.array([.9,-.3])/np.linalg.norm([.9,-.3])
    def velocity(distance):
        pose = np.r_[GOAL[:2]-distance*direction,GOAL[2]]
        return ex.step(pose,.08,0.,lambda a,b:True,posture_ready=False,body_velocity=[0.,.08])[0][:2]
    assert np.linalg.norm(velocity(.12001)-velocity(.11999)) < .0001
    assert np.linalg.norm(velocity(.16501)-velocity(.16499)) < .0001


def test_slow_sim_still_allows_the_measured_gait_its_ten_seconds_of_progress():
    ex,clock=controller()
    tick(ex, START)
    clock[0]=4.
    # At RTF 0.2 this trace spends ten wall seconds without a new best pose
    # during only two seconds of the gait. Both clocks keep advancing.
    ex.step(PIVOT,.05,0.,lambda a,b:True,posture_ready=False,measurement_time=5.)
    for n in range(1,51):
        clock[0]=4.+n
        ex.step(PIVOT,.05,0.,lambda a,b:True,posture_ready=False,measurement_time=5.+.2*n)
    clock[0]+=1.
    with pytest.raises(ParkingMiss, match='no measured progress'):
        ex.step(PIVOT,.05,0.,lambda a,b:True,posture_ready=False,measurement_time=15.2)


def test_direct_grasp_uses_measured_direction_and_plant_clock_without_a_pivot():
    # D100 direct parking. The UI reported >10 wall seconds in only ~1.5 plant seconds.
    start = np.array([.05204,.23085,-.12258])
    goal = np.array([.41703,-.07757,-.12258])
    pose = np.array([.12626,.15478,-.15919])
    clock = [0.]
    ex = BaseExecutor(Settings(), lambda: clock[0])
    ex.start(BaseGoal(goal,[start,goal],np.zeros(4),dict(kind='grasp',target_reach_m=.5)),start,1)
    c, s = np.cos(pose[2]), np.sin(pose[2])
    delta = goal[:2] - pose[:2]
    expected = np.array([[c,s],[-s,c]]) @ delta * ex.s.base_speed_mps / np.linalg.norm(delta)
    for wall, plant in [(0.,107.8), (6.,108.7), (11.,109.3)]:
        clock[0] = wall
        cmd, done = ex.step(pose,.1,0.,lambda a,b: True,posture_ready=False,
            body_velocity=[-.02,.11],measurement_time=plant)
        np.testing.assert_allclose(cmd[:2],expected)
        assert not done and ex.deadline == ex.s.base_timeout_s
    clock[0] = 12.
    with pytest.raises(ParkingMiss, match='no measured progress'):
        ex.step(pose,.1,0.,lambda a,b:True,posture_ready=False,measurement_time=117.9)


@pytest.mark.parametrize('last_timestamp,reason',[(5.,'stalled'),(4.9,'invalid'),(np.nan,'invalid')])
def test_stalled_or_reset_source_clock_cannot_extend_certified_translation(last_timestamp,reason):
    ex,clock=controller()
    tick(ex,START)
    clock[0]=5.
    ex.step(PIVOT,.05,0.,lambda a,b:True,posture_ready=False,measurement_time=5.)
    clock[0]+=.6
    with pytest.raises(RuntimeError,match=reason):
        ex.step(PIVOT,.05,0.,lambda a,b:True,posture_ready=False,measurement_time=last_timestamp)

@pytest.mark.parametrize('blocked', ['first', 'last', None])
def test_overlap_certifies_both_legs_and_returns_to_original_final_controller(blocked):
    ex,clock = controller()
    pose = np.r_[GOAL[:2]-[.3,0],GOAL[2]-.135]
    calls = []
    def clear(a,b):
        calls.append((a.copy(),b.copy()))
        near = lambda p: np.isclose(np.linalg.norm(p[:2]-GOAL[:2]),.111)
        return not ((blocked=='first' and near(b)) or (blocked=='last' and near(a)))
    v,_ = tick(ex,pose,clear)
    if blocked:
        assert ex.grasp_translation_started is None and ex.deadline == 90.
        assert not v[:2].any() and ex.stage=='turn_before_translation'
        return
    assert ex.stage=='turn_and_approach' and np.linalg.norm(v[:2])>0 and 0<v[2]<=.04
    np.testing.assert_allclose(calls[0][1],calls[1][0])
    np.testing.assert_allclose(calls[1][1],GOAL)
    old,_ = controller()
    tick(old,PIVOT)
    near = np.r_[GOAL[:2]-[.110,0], GOAL[2]-.02]
    old.approach_axis=np.array([1.,0.])
    np.testing.assert_allclose(tick(ex,near)[0],tick(old,near)[0])
    assert ex.stage=='approach' and ex.overlap_finished
