"""A slow arrival correction moves the body while retaining planted feet."""
import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from elesim_sim.robot.go2.pympc_controller import planted_body_joint_target
from elesim_sim.robot.go2.planted_stance import PlantedStanceHold
from elesim_sim.robot.go2.foot_workspace import foot_position_body
from elesim_sim.robot.go2.locomotion.kinematics import GO2_STAND_Q,GO2_LEG_JOINTS
from elesim_sim.robot.go2.locomotion.types import Go2Command
from workbench.tests.apps.sim.scenarios.go2.test_67_braking_latch import walking


def feet():
    q=np.array([GO2_STAND_Q[name] for name in GO2_LEG_JOINTS]).reshape(4,3)
    return np.array([foot_position_body(i,angles) for i,angles in enumerate(q)])


@pytest.mark.parametrize('shift,yaw',[([.025,0.,0.],0.),([0.,-.025,0.],0.),
    ([.015,-.015,0.],.04),([0.,0.,0.],-.05)])
def test_joint_ik_places_the_body_without_moving_anchored_feet(shift,yaw):
    before=feet()
    q=planted_body_joint_target(before,shift,yaw,np.full((4,3),-np.pi),np.full((4,3),np.pi))
    after=np.array([foot_position_body(i,a) for i,a in enumerate(q.reshape(4,3))])
    np.testing.assert_allclose(after@Rotation.from_euler('z',yaw).as_matrix().T+shift,before,atol=1e-10)


def test_workspace_violation_cannot_produce_a_joint_reference():
    with pytest.raises(ValueError,match='workspace'):
        planted_body_joint_target(feet(),[1.,0.,0.],0.,np.full((4,3),-np.pi),np.full((4,3),np.pi))


def test_small_intent_finishes_landing_then_uses_leg_control_without_restarting_gait():
    c,calls=walking();c._command_shaper.set_target(Go2Command(vx=.02))
    c._kin.stand_q=np.zeros(12)
    c._contact_gait.confirmed[:]=True;c._contact_gait.load[:]=1.;c._contact_gait.blocked=False
    c._contact_gait.contact_age[:]=.04
    trimmed=[];c._trim_standing_body=lambda:trimmed.append(True) or True
    for _ in range(100):c._step()
    assert c.locomotion_stage=='stand' and trimmed
    assert calls.count('begin_stand')==1


def test_trim_integrates_once_in_a_fixed_anchor_frame_and_stops_at_workspace_bound():
    c,_=walking();c._standing_q=np.array([GO2_STAND_Q[n] for n in GO2_LEG_JOINTS])
    c._foot_lower=np.full((4,3),-np.pi);c._foot_upper=np.full((4,3),np.pi)
    c._kin.stand_q=np.zeros(12);c._cmd=Go2Command(vx=.02);c._dt=.1
    for _ in range(10):assert c._trim_standing_body()
    np.testing.assert_allclose(c._stand_trim_anchor,feet())
    np.testing.assert_allclose(c._stand_trim_displacement,[.02,0.,0.])
    q=c._standing_q.copy();anchor=c._stand_trim_anchor.copy()
    c._cmd=Go2Command()
    assert c._trim_standing_body()
    np.testing.assert_allclose(c._standing_q,q)
    np.testing.assert_array_equal(c._stand_trim_anchor,anchor)
    c._cmd=Go2Command(vx=.02)
    for _ in range(100):
        if not c._trim_standing_body():break
    else:raise AssertionError('unbounded planted-body shift')
    assert np.linalg.norm(c._stand_trim_displacement[:2])<=.05


def test_held_body_corrects_pose_at_bounded_rate_without_moving_the_foot_references():
    nominal=np.array([GO2_STAND_Q[n] for n in GO2_LEG_JOINTS])
    hold=PlantedStanceHold(nominal,np.zeros(3),Rotation.identity())
    lower,upper=np.full((4,3),-np.pi),np.full((4,3),np.pi)
    measured=Rotation.from_euler('xyz',[.01,.02,0.])
    q=hold.update(np.array([.006,0.,-.003]),measured,.05,lower,upper)
    assert not np.allclose(q,nominal)
    assert hold.shift[0]<0. and hold.shift[2]>0. and hold.turn[1]<0.
    assert np.linalg.norm(hold.shift)<=.018*.05+1e-12
    assert np.linalg.norm(hold.turn)<=.08*.05+1e-12
    for _ in range(50):
        q=hold.update(np.array([.006,0.,-.003]),measured,.05,lower,upper)
    assert np.linalg.norm(hold.shift)<=.006+1e-12
    assert np.linalg.norm(hold.turn)<=.025+1e-12
    relative_feet=np.array([foot_position_body(i,a) for i,a in enumerate(q.reshape(4,3))])
    np.testing.assert_allclose(relative_feet @ Rotation.from_rotvec(hold.turn).as_matrix().T
                               + hold.shift, hold.feet,atol=1e-10)


def test_body_hold_arms_only_at_rest_on_measured_support():
    c,_=walking()
    c._state_reader=None
    c._foot_lower=np.full((4,3),-np.pi);c._foot_upper=np.full((4,3),np.pi)
    nominal=np.array([GO2_STAND_Q[n] for n in GO2_LEG_JOINTS])
    c._kin.stand_q = nominal
    c._reset_standing_reference()
    base=np.r_[np.zeros(3),[0.,0.,0.,1.],nominal]
    dq=np.zeros(18);normal=np.array([20.,0.,20.,20.])
    c._bridge.read_pin_q_dq=lambda **kw:(base,dq)
    c._normal_contact_forces=lambda **kw:normal
    np.testing.assert_array_equal(c._hold_standing_body(nominal),nominal)
    assert c._stance_hold is None
    normal[1]=20.;dq[0]=.1;c._sim_time+=.05
    c._hold_standing_body(nominal)
    assert c._stance_hold is None
    dq[0]=0.;c._sim_time+=.05
    c._hold_standing_body(nominal)
    assert c._stance_hold is not None
    base[0]=.002;c._sim_time+=.05
    assert not np.allclose(c._hold_standing_body(nominal),nominal)


@pytest.mark.parametrize("yaw", [1.2, -2.9])
def test_first_support_levels_the_body_without_resetting_heading_or_position(yaw):
    nominal = np.array([GO2_STAND_Q[n] for n in GO2_LEG_JOINTS])
    position = np.array([.8, -.2, .295])
    measured = Rotation.from_euler("xyz", [.008, -.018, yaw])
    hold = PlantedStanceHold(nominal, position, measured)
    np.testing.assert_array_equal(hold.position, position)
    np.testing.assert_allclose(hold.rotation.as_euler("xyz"), [0., 0., yaw], atol=1e-12)
    np.testing.assert_array_equal(hold.command, nominal)
    limit = np.full((4, 3), np.pi)
    hold.update(position, measured, .05, -limit, limit)
    assert hold.turn[0] < 0. and hold.turn[1] > 0.
    assert np.linalg.norm(hold.turn) <= .08 * .05 + 1e-12
    np.testing.assert_array_equal(hold.shift, np.zeros(3))


def test_legs_level_while_settling_then_hold_one_position_through_hug():
    c, _ = walking()
    c._state_reader = None
    c._foot_upper = np.full((4, 3), np.pi)
    c._foot_lower = -c._foot_upper
    nominal = c._kin.stand_q = np.array([GO2_STAND_Q[n] for n in GO2_LEG_JOINTS])
    c._reset_standing_reference()
    c._pose_stage = "stand"
    base = np.r_[0., 0., .305, Rotation.from_euler("y", .01).as_quat(), nominal]
    dq = np.zeros(18)
    dq[2] = -.004
    c._bridge.read_pin_q_dq = lambda **kw: (base, dq)
    loads = np.full(4, 35.)
    c._normal_contact_forces = lambda **kw: loads

    def sample(height):
        base[2] = height
        c._sim_time += .05
        c._hold_standing_body(nominal)

    sample(.305)
    sample(.301)
    hold = c._stance_hold
    assert hold.turn[1] < 0. and hold.position is None
    np.testing.assert_array_equal(hold.shift, np.zeros(3))
    dq[2] = 0.
    loads[0] = 0.
    sample(.299)
    assert hold.position is None
    loads[0] = 35.
    sample(.297)
    c.enable_supported_stand()
    dq[2] = -.005
    sample(.295)
    assert c._stance_hold is hold
    assert hold.position[2] == .297 and hold.shift[2] > 0.


def test_held_crawl_stays_in_gait_after_exhausting_planted_workspace():
    c, calls = walking()
    c._trim_needs_step = True
    c._contact_gait.time = 2. / c._config.gait_hz
    c._contact_gait.confirmed[:] = True
    c._contact_gait.blocked = False
    c._command_shaper.set_target(Go2Command(vx=.025))
    for _ in range(30):
        c._step()
    assert c._trim_needs_step and c.locomotion_stage == 'walk'
    assert 'begin_stand' not in calls
    c._command_shaper.set_target(Go2Command())
    c._step()
    assert not c._trim_needs_step


@pytest.mark.parametrize("speed, expected_travel", [(.025, .015), (.005, .04), (-.025, -.05)])
def test_loaded_trim_leaves_forward_room_before_stepping(speed, expected_travel):
    c, _ = walking()
    c._payload = object()
    c._config.pose_transition_s = .35
    c._config.ready_pose_s = .12
    c._config.gait_hz = 2.2
    c._standing_q = np.array([GO2_STAND_Q[n] for n in GO2_LEG_JOINTS])
    c._foot_lower = np.full((4, 3), -np.pi)
    c._foot_upper = np.full((4, 3), np.pi)
    c._dt = .02
    c._cmd = Go2Command(vx=speed)
    for _ in range(600):
        if not c._trim_standing_body():
            break
    else:
        pytest.fail("loaded trim did not hand off to stepping")
    assert c._stand_trim_displacement[0] == pytest.approx(expected_travel, abs=.001)


def test_loaded_forward_crawl_bounds_odometry_correction_and_clears_on_release():
    from types import SimpleNamespace
    from workbench.tests.apps.sim.scenarios.go2.test_68_accelerating_footholds import sample_controller

    c, q, _ = sample_controller()
    c._payload = SimpleNamespace(apply=lambda *args, **kwargs: None)
    c._trim_needs_step = True
    c._crawl_reference_xy = None
    c._cmd = Go2Command(vx=.025)
    c._command_shaper.set_target(c._cmd)
    c._sample()
    q[0] += .20
    sample, *_ = c._sample()
    assert sample.desired_com_velocity[0] == pytest.approx(0.)
    assert np.linalg.norm(c._crawl_reference_xy - q[:2]) == pytest.approx(.05)
    c._settling = True
    c._sample()
    assert c._crawl_reference_xy is None
