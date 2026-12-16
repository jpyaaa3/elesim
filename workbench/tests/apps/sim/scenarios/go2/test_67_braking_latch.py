"""Latch four-foot braking before another swing can miss the stop window."""
from types import SimpleNamespace

import numpy as np
import pytest

from elesim_sim.robot.go2.locomotion.command import Go2CommandShaper
from elesim_sim.robot.go2.locomotion.pose import JointPoseTransition
from elesim_sim.robot.go2.locomotion.types import Go2Command
from workbench.tests.apps.sim.scenarios.go2.torque_support import controller
from elesim_sim.robot.go2.pympc_controller import slow_step_needs_braking


def walking(backend='jax_mppi'):
    c, state = controller()
    c._solver.backend = backend
    c._solver.reset = lambda: None
    c._sim_time = 1.2  # Wall clock and contact-gait clock are independent.
    c._config.command_idle_threshold = .05
    c._command_shaper = Go2CommandShaper(stop_dwell_s=.2)
    c._command_shaper._zero_since_s = .99
    c._bridge = SimpleNamespace(last_q=np.r_[np.zeros(3), [0., 0., 0., 1.], np.zeros(12)],
                                last_dq=np.zeros(18))
    c._pose_stage, c._torque_mode_active, c._faulted = 'walk', True, False
    c._braking_supported_since = None
    c._pose_transition = JointPoseTransition(.35)
    c._pose_transition.reset(np.zeros(12))
    c._sample = lambda: (state, state.feet_world, np.zeros((4, 3)),
                         np.tile(np.eye(3), (4, 1, 1)), np.zeros(12))
    c._torques = lambda *_: np.zeros(12)
    c._entity.control_dofs_force = lambda *_args, **_kw: None
    c._as_force_tensor = np.asarray  # Exercise the state machine on the fake entity.
    calls = []
    c._entity.control_dofs_position = lambda *_args, **_kw: calls.append('position')
    def begin():
        calls.append('begin_stand')
        c._pose_transition.begin(np.zeros(12), np.full(12, .1))
        c._pose_stage = 'to_stand'
    c._begin_stand_pose = begin
    c._check_stand_handoff = lambda: setattr(c,'_pose_stage','stand')
    return c, calls


@pytest.mark.parametrize('phase', [.05, .3, .55, .8])
def test_gpu_freezes_new_liftoffs_after_braking_dwell_while_the_current_foot_lands(phase):
    c, calls = walking()
    c._contact_gait.time = phase/c._config.gait_hz
    c._contact_gait.confirmed[0] = False
    c._contact_gait.load[0] = 0.
    c._contact_gait.blocked = True
    c._step()
    assert c._settling
    assert c._pose_stage == 'walk'
    assert not c._contact_gait.confirmed[0]
    assert calls == []


@pytest.mark.parametrize('phase', [.05, .3, .55, .8])
def test_actual_four_foot_support_owns_the_gpu_handoff_not_the_wall_clock_phase(phase):
    c, calls = walking()
    c._contact_gait.time = phase/c._config.gait_hz
    c._contact_gait.confirmed[:] = True
    c._contact_gait.load[:] = 1.
    c._contact_gait.contact_age[:] = .04
    c._contact_gait.blocked = False
    for _ in range(round(.12/c._dt)):c._step()
    assert c._pose_stage == 'walk'
    for _ in range(2):
        if c._pose_stage=='walk':c._step()
    assert c._pose_stage == 'to_stand'
    assert calls == ['begin_stand', 'position']


def test_legacy_cpu_keeps_its_nominal_support_window():
    c, calls = walking('acados')
    c._step()
    assert c._pose_stage == 'walk'
    assert not c._settling
    assert calls == []


def test_braking_discards_the_propulsive_warm_start_and_shaped_reference_immediately():
    c,_=walking()
    c._walk_started_s=1.
    c._solve_stride=2
    c._step_i=1
    c._command_shaper.current=Go2Command(vx=.08)
    resets=[]
    c._solver.reset=lambda:resets.append(c._sim_time)
    assert c._command_scale()==1. and not c._force_solve_due(c._last_contacts)
    c._step()
    assert c._command_shaper.current.vx>0.
    assert c._command_scale()==0. and c._force_solve_due(c._last_contacts)
    c._step()
    assert len(resets)==1


@pytest.mark.parametrize('command,measured,expected', [
    ([.08,0.],[.302,.248],True), ([.08,0.],[.075,.015],False),
    ([.06,0.],[0.,-.15],True), ([.35,0.],[.32,.02],False),
])
def test_slow_steps_recover_measured_planar_overspeed(command,measured,expected):
    assert bool(slow_step_needs_braking(command,measured)) is expected


@pytest.mark.parametrize('backend', ['jax_mppi', 'acados'])
def test_a_nonzero_reversal_does_not_latch_braking_at_the_zero_crossing(backend):
    c, calls = walking(backend)
    c._command_shaper.set_target(Go2Command(vx=-.8))
    c._step()
    assert not c._settling
    assert c._pose_stage == 'walk'
    assert calls == []


@pytest.mark.parametrize('command',[Go2Command(vx=.004),Go2Command(vy=-.004),Go2Command(yaw_rate=.003)])
def test_small_goal_corrections_do_not_trigger_a_stand_transition(command):
    c,calls=walking()
    c._command_shaper.set_target(command)
    c._step()
    assert not c._settling and c.locomotion_stage=='walk'
    assert not calls


def test_zero_command_hands_normal_walking_tilt_to_leg_position_leveling():
    from scipy.spatial.transform import Rotation
    c,calls=walking()
    c._bridge.last_q[3:7]=Rotation.from_euler('xyz',[.12,-.1,.2]).as_quat()
    c._contact_gait.confirmed[:]=True;c._contact_gait.load[:]=1.
    c._contact_gait.contact_age[:]=.04
    c._contact_gait.blocked=False
    for _ in range(round(.12/c._dt)+2):
        if c._pose_stage=='walk':c._step()
    assert c.locomotion_stage=='to_stand'
    assert calls==['begin_stand','position']


def test_braking_support_dwell_restarts_if_a_foot_unloads():
    c,calls=walking()
    c._contact_gait.confirmed[:]=True;c._contact_gait.load[:]=1.
    c._contact_gait.contact_age[:]=.04;c._contact_gait.blocked=False
    for _ in range(6):
        c._step()
    assert c._braking_supported_since is not None
    c._contact_gait.contact_age[0]=.02
    c._step()
    assert c._braking_supported_since is None
    c._contact_gait.contact_age[0]=.04
    for _ in range(8):c._step()
    assert c._pose_stage == 'walk' and not calls
    for _ in range(6):
        if c._pose_stage == 'walk':
            c._step()
    assert calls == ['begin_stand', 'position']


def test_position_handoff_waits_for_measured_level_not_just_finished_joint_blend():
    from scipy.spatial.transform import Rotation
    from elesim_sim.robot.go2.pympc_controller import PyMpcGenesisController
    c,_=walking()
    c._pose_stage='to_stand';c._state_reader=None
    c._stand_check_started=None;c._stand_quiet_since=None;c._stand_releveled=False
    q=c._bridge.last_q
    q[3:7]=Rotation.from_euler('y',.19).as_quat()
    c._bridge.read_pin_q_dq=lambda **_: (q,np.zeros(18))
    c._normal_contact_forces=lambda **_:np.full(4,30.)
    c._kin.stand_q=np.zeros(12)
    c._standing_q = np.full(12, .03)
    c._foot_lower = np.full((4, 3), -.5)
    c._foot_upper = np.full((4, 3), .14)
    c._foot_upper[0, 0] = .2
    c._in_place_pose=lambda _:np.full(12,.12)
    check=lambda:PyMpcGenesisController._check_stand_handoff(c)
    check()
    c._sim_time+=.13
    check()
    assert c._pose_stage=='to_stand' and c._stand_releveled
    np.testing.assert_allclose(c._standing_q, [.15] + [.14] * 11)
    q[3:7]=[0.,0.,0.,1.]
    check()
    c._sim_time+=.13
    check()
    assert c._pose_stage=='stand'


def test_quiet_tripod_can_lower_unloaded_foot_but_cannot_report_stand():
    from elesim_sim.robot.go2.pympc_controller import PyMpcGenesisController
    c, _ = walking()
    c._pose_stage = 'to_stand'
    c._state_reader = c._stand_check_started = c._stand_quiet_since = None
    c._stand_releveled = False
    c._bridge.read_pin_q_dq = lambda **_: (c._bridge.last_q, np.zeros(18))
    loads = np.array([30., 30., 0., 30.])
    c._normal_contact_forces = lambda **_: loads
    c._kin.stand_q = np.zeros(12)
    seen = []
    def level(_, *, support):
        seen.append(support.tolist())
        return np.zeros(12)
    c._in_place_pose = level
    check = lambda: PyMpcGenesisController._check_stand_handoff(c)
    check()
    c._sim_time += .13
    check()
    assert seen == [[True, True, False, True]] and c._pose_stage == 'to_stand'
    loads[2] = 30.
    check()
    assert c._pose_stage == 'to_stand'
    c._sim_time += .13
    check()
    assert c._pose_stage == 'stand'
