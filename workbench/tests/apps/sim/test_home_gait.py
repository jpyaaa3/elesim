from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from elesim_protocol import SimMappingConfig
from elesim_protocol.payloads import MotionCommandRequest
from elesim_sim.control_state import SimulationStateSource
from elesim_sim.robot.go2.home_gait.controller import HomeGait, ROOT, Sample
from elesim_sim.robot.go2.home_gait.equations import LEG_ORDER, STAND_Q


@pytest.fixture
def policy_torch():
    torch = pytest.importorskip("torch")
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield torch
    finally:
        torch.set_num_threads(previous)


class Mpc:
    locomotion_stage = 'stand'
    fault_reason = ''

    def set_command(self, cmd):
        self.command = cmd

    def resume_from_external_gait(self):
        self.locomotion_stage = 'to_stand'


def setup_gait():
    gait = HomeGait.__new__(HomeGait)
    gait.clear()
    gait.data = {}
    for p in ROOT.glob('*.npz'):
        with np.load(p) as d:
            gait.data[p.stem] = dict(d)
    gait.ref = gait.data['loaded_stand']
    ref = gait.ref
    rotation = Rotation.from_euler('xyz',ref['rpy'][None]).inv()
    feet = rotation.inv().apply(ref['feet'])[None] + ref['body']
    sample = Sample(ref['body'][None],rotation,np.zeros((1,3)),np.zeros((1,3)),
                    ref['joints'][None],np.zeros((1,12)),feet,np.full((1,4),50.))
    gait.sample = lambda:sample
    gait.solved_loads = sample.loads
    commands = []
    gait.robot = SimpleNamespace(set_dofs_kp=lambda *a,**kw:None,set_dofs_kv=lambda *a,**kw:None,
                                 control_dofs_position=lambda q,**kw:commands.append(q))
    gait.indices = list(range(12))
    return gait,sample,commands


@pytest.mark.parametrize('mode',['left','right','cw','ccw'])
@pytest.mark.parametrize('arm_home', [True, False])
def test_one_writer_then_measured_handoff(mode, arm_home):
    gait,s,commands = setup_gait()
    # The actor trim is isolated here. The actual transferred equations and
    # packaged brake tables run in both directions.
    gait.predict_pivot = lambda *args: None
    mpc = Mpc()
    gait.request = mode
    for _ in range(24):
        assert not gait.drive(mpc,arm_home,True)
    assert gait.drive(mpc,arm_home,True)
    assert len(commands)==1
    gait.request = 'brake'
    for _ in range(240):
        if not gait.drive(mpc,arm_home,False):
            break
    assert gait.phase=='landing' and gait.reason=='stand'
    assert np.isfinite(commands).all()
    np.testing.assert_allclose(commands[-1], STAND_Q[LEG_ORDER],atol=1e-8)
    assert mpc.locomotion_stage=='to_stand'
    gait.request=mode
    assert not gait.drive(mpc,arm_home,True)
    mpc.locomotion_stage='stand'
    assert not gait.drive(mpc,arm_home,True)
    assert not gait.drive(mpc,arm_home,True)
    assert gait.phase=='mpc'


def test_non_home_arm_can_transfer_from_running_mppi():
    gait, _, _ = setup_gait()
    gait.phase = "mpc"
    gait.receive("forward", 1, "teleop-forward")
    mpc = Mpc()
    mpc.locomotion_stage = 'walk'
    mpc._solver = SimpleNamespace(backend="jax_mppi")
    mpc.take_running_gait = lambda: None
    attempts = []
    gait.transfer.enter = lambda owner, controller, request: attempts.append(request) or True
    assert not gait.drive(mpc, False, True)
    assert attempts == ["forward"]


def test_failed_admission_and_emergency_latch():
    gait,s,commands = setup_gait()
    mpc=Mpc()
    gait.request='left'
    mpc.locomotion_stage='walk'
    assert not gait.drive(mpc,False,True)
    mpc.locomotion_stage='stand'
    assert not gait.drive(mpc,True,True)
    assert gait.phase=='mpc'
    gait.request=None
    gait.drive(mpc,True,False)
    assert gait.phase=='idle'
    gait.request='left'
    gait.solved_loads=s.loads
    for _ in range(25):
        gait.drive(mpc,True,True)
    assert len(commands)==1
    s.pos=s.pos+[[.15,0,0]]
    assert not gait.drive(mpc,True,True)
    assert gait.reason=='lateral tracking' and len(commands)==1


def test_motion_lease_and_command_expiry_clear_intent():
    now=[0.]
    state=SimulationStateSource(SimMappingConfig(), clock=lambda: now[0], home_gait_enabled=True)
    state.apply_command({'command':'torque_on'})
    target=dict(command='target',source='mobile_manipulation',q=[-.12,0,-.59,.59],
                go2_vel=[0,0,.1],home_gait='ccw')
    state.apply_target(target)
    assert state.gait_motion()[:2]==((0.,0.,.1),'ccw')
    now[0]=.51
    assert state.gait_motion()[:2]==((0.,0.,0.),None)
    state.apply_target(target)
    state.revoke_control()
    assert state.gait_motion()[:2]==((0.,0.,0.),None)


@pytest.mark.parametrize("fields,reason", [
    ({"home_gait": "forward"}, "requires a mobile base target"),
    ({"go2_vel": [0, 0, 0]}, "direction must agree"),
    ({"home_gait": "cw"}, "direction must agree"),
    ({"source": "teleop"}, "requires a mobile base target"),
    ({"command": "estop"}, "requires a mobile base target"),
])
def test_rejected_home_gait_command(fields, reason):
    target = dict(command="target", source="mobile_manipulation", q=[-.12, 0, -.59, .59],
                  go2_vel=[0, 0, .1], home_gait="ccw")
    with pytest.raises(ValueError, match=reason):
        MotionCommandRequest.from_payload(dict(target, **fields))


def test_fast_sim_cannot_outrun_the_last_corridor_authorization():
    gait,s,commands = setup_gait()
    mpc=Mpc()
    for _ in range(51):
        gait.receive('left',1)
        gait.drive(mpc,True,True)
    assert gait.phase=='landing' and commands
    assert gait.reason=='outside gait envelope'


def test_high_stand_holds_loaded_command_then_waits_for_consecutive_samples():
    from elesim_sim.robot.go2.foot_workspace import foot_position_body
    from elesim_sim.robot.go2.planted_stance import anchored_joint_target
    from elesim_sim.robot.go2.home_gait.equations import JOINT_ORDER
    gait, s, commands = setup_gait()
    mpc = Mpc()
    mpc._foot_lower = np.tile([-1., -1., -2.8], (4, 1))
    mpc._foot_upper = np.tile([1., 3., -.4], (4, 1))
    mpc._stance_hold = None
    ref_q = s.q.copy()
    ref_pos = s.pos.copy()
    shift = np.array([0., 0., .017773])
    feet = np.array([foot_position_body(i,q) for i,q in enumerate(s.q[0,LEG_ORDER].reshape(4,3))])
    high = anchored_joint_target(feet,s.rot.apply(shift)[0],np.eye(3),mpc._foot_lower,mpc._foot_upper)
    s.pos = ref_pos + shift
    s.q = high[None,JOINT_ORDER]
    mpc._standing_q = high + .005
    gait.request = 'left'
    assert gait.drive(mpc,True,True)
    np.testing.assert_allclose(commands[-1],mpc._standing_q,atol=1e-10)
    s.q,s.pos = ref_q,ref_pos
    for _ in range(24):
        assert gait.drive(mpc,True,True)
        assert gait.tick == 0
    assert gait.drive(mpc,True,True)
    assert gait.tick == 1 and gait.phase == 'travel'


def test_unreachable_fixed_foot_rejects_without_leg_output():
    gait,s,commands = setup_gait()
    gait.request='cw'
    s.feet[0,0,0] += .035
    assert not gait.drive(Mpc(),True,True)
    assert gait.reason == 'fixed feet cannot reach policy footprint'
    assert commands == []


def test_replacing_segment_during_entry_releases_to_stationary_mpc():
    gait,s,commands = setup_gait()
    gait.predict_pivot = lambda *args: None
    mpc=Mpc()
    gait.receive('cw',1,'first')
    assert not gait.drive(mpc,True,True)
    gait.receive('cw',2,'second')
    assert not gait.drive(mpc,True,True)
    assert not commands and gait.phase=='mpc' and gait.reason=='entry withdrawn'
    assert mpc.locomotion_stage == 'stand'


def test_optional_gait_segment_and_motor_count_contract():
    from elesim_protocol.payloads import TelemetryPayload
    target=dict(command='target',source='mobile_manipulation',q=[-.12,0,-.59,.59],
                go2_vel=[0,0,-.2],home_gait='cw',home_gait_segment='pivot1')
    state=SimulationStateSource(SimMappingConfig(),home_gait_enabled=True)
    state.apply_command({'command':'torque_on'})
    state.apply_target(target)
    assert state.gait_motion()[3]=='pivot1'
    target.pop('home_gait')
    with pytest.raises(ValueError, match="segment requires gait request"):
        MotionCommandRequest.from_payload(target)
    report=dict(phase='travel',segment='pivot1',outputs=123,reason='')
    TelemetryPayload.from_payload(dict(home_gait_status=report))
    with pytest.raises(ValueError, match="home gait outputs"):
        TelemetryPayload.from_payload(dict(home_gait_status=dict(report,outputs=-1)))


@pytest.mark.parametrize(('vx','vy','expected'),[(1,1,'forward_left'),(1,-1,'forward_right'),
                                                 (-1,1,'backward_left'),(-1,-1,'backward_right')])
def test_diagonal_teleop_and_capability_motion(vx, vy, expected):
    state = SimulationStateSource(SimMappingConfig(), home_gait_enabled=True)
    state.apply_command({'command':'torque_on'})
    motion = dict(command='target',source='go2_teleop',go2_vel=[vx*.12,vy*.12,0])
    state.apply_target(motion)
    assert state.gait_motion()[1] == expected
    state.apply_target(dict(motion,go2_vel=[0,0,0]))
    assert state.gait_motion()[1]=='brake'
    state.apply_target(dict(motion,source='target'))
    assert state.gait_motion()[1] is None
    automatic = dict(motion,source='mobile_manipulation',q=[-.12,0,-.59,.59],home_gait=expected)
    state.apply_target(automatic)
    with pytest.raises(ValueError, match="diagonal must agree"):
        state.apply_target(dict(automatic,go2_vel=[-vx*.12,vy*.12,0]))


def test_manual_second_key_waits_for_measured_stand_and_does_not_retry_rejected_chord():
    gait, _, _ = setup_gait()
    mpc = Mpc()
    gait.receive('brake', 1, 'teleop-brake')
    assert not gait.drive(mpc, True, True)
    mpc.locomotion_stage = 'walk'
    gait.receive('forward_right', 2, 'teleop-forward_right')
    assert not gait.drive(mpc, True, True)
    assert gait.phase == 'mpc' and mpc.command.vx == 0 and mpc.command.vy == 0
    mpc.locomotion_stage = 'stand'
    assert not gait.drive(mpc, True, True)
    assert gait.phase == 'idle'
    gait.mode = 'forward_right'
    gait.phase = 'mpc'
    assert not gait.drive(mpc, True, True)
    assert gait.phase == 'mpc'

def test_explicit_teleop_release_finishes_landing_but_lease_revocation_wins():
    now = [0.]
    state = SimulationStateSource(SimMappingConfig(), clock=lambda: now[0], home_gait_enabled=True)
    state.apply_command({'command': 'torque_on'})
    target = dict(command='target', source='go2_teleop', go2_vel=[.1, -.1, 0.])
    state.apply_target(target)
    now[0] += .6
    assert state.gait_motion()[1] is None
    state.apply_target(dict(target, go2_vel=[0., 0., 0.]))
    now[0] += 1.
    velocity, request, sequence, segment, _ = state.gait_motion()
    assert velocity == (0., 0., 0.) and request == 'brake'
    gait, _, _ = setup_gait()
    gait.mode = 'forward_right'
    gait.phase = 'brake'
    gait.stop = 0.
    gait.loaded_stand_target = gait.ref['joints'][LEG_ORDER].copy()
    gait.advance = lambda s: setattr(gait, 'tick', gait.tick + 1)
    mpc = Mpc()
    adopted = []
    mpc.adopt_external_stand = adopted.append
    gait.receive(request, sequence, segment)
    for _ in range(99):
        assert gait.drive(mpc, True, False)
    assert not gait.drive(mpc, True, False)
    assert gait.reason == 'stand' and len(adopted) == 1
    np.testing.assert_array_equal(adopted[0], gait.loaded_stand_target)
    state.revoke_control()
    assert state.gait_motion()[1] is None


@pytest.mark.parametrize("mode,segment", [
    ("ccw","automatic-d100"), ("forward_right","teleop-forward_right"),
    ("left","teleop-left"), ("cw","teleop-cw"),
])
def test_entry_replants_from_recorded_d100_joints_and_checks_support(mode,segment):
    from elesim_sim.robot.go2.foot_workspace import foot_position_body

    gait, sample, commands = setup_gait()
    mpc = Mpc()
    mpc._config = SimpleNamespace(stand_kp=90.)
    # Joint-major encoder offsets and floor reactions at the rejected CCW entry.
    sample.q = sample.q + [[-.08161,.28490,.05804,.01341,-.05000,-.21332,
                             -.45032,-.33528,.03757,-.03023,.16518,.11192]]
    sample.loads[:] = [38.34,49.63,47.34,53.59]
    sample.pos = sample.pos.copy()
    sample.pos[0,2] = .32269
    sample.rot = Rotation.from_euler('xyz',gait.ref['rpy'][None] + [[-.01177,.01805,0]]).inv()
    q = sample.q[0,LEG_ORDER].reshape(4,3)
    local = np.array([foot_position_body(i,j) for i,j in enumerate(q)])
    sample.feet = sample.pos[:,None] + sample.rot.inv().apply(local)[None]
    # The FK convention measures the link origin; use the measured level floor.
    sample.feet[0,:,2] = np.mean(sample.feet[0,:,2])
    mpc._foot_lower = np.tile([-1.,-1.,-2.8],(4,1))
    mpc._foot_upper = np.tile([1.,3.,-.4],(4,1))
    mpc._stance_hold = None
    mpc._standing_q = q.ravel()
    gait.receive(mode,1,segment)
    assert gait.drive(mpc,True,True)
    assert gait.entry_steps is not None
    np.testing.assert_allclose(commands[0],q.ravel(),atol=1e-6)
    assert gait.tick == 0
    support = (gait.entry_steps.leg+1)%4
    sample.loads[0,support] = 0
    assert not gait.drive(mpc,True,True)
    assert gait.reason.startswith('entry step lost tripod support')
    assert gait.phase == 'landing'


def test_replanted_pivot_waits_for_measured_stand_before_first_policy_output():
    gait, sample, commands = setup_gait()
    mpc = Mpc()
    gait.predict_pivot = lambda *args: None
    gait.receive('ccw', 1, 'auto-pivot')
    gait.mode = 'ccw'
    gait.phase = 'entry'
    gait.entry_segment = gait.segment
    gait.replanted = gait.wrote_legs = True
    gait.entry_origin = sample.pos[0].copy(), sample.rot.inv()[0]
    gait.settle_start = gait.entry_ticks
    gait.settle_target = sample.q[0, LEG_ORDER].copy()
    gait.settle_anchors = sample.feet.copy()
    sample.q = sample.q.copy()
    sample.q[0,0] += np.deg2rad(4)
    for tick in range(40):
        gait.receive('ccw', tick+2, 'auto-pivot')
        assert gait.drive(mpc,True,True)
        assert gait.tick == 0
    sample.q[0,0] -= np.deg2rad(4)
    for tick in range(24):
        gait.receive('ccw', tick+42, 'auto-pivot')
        assert gait.drive(mpc,True,True)
        assert gait.tick == 0
    assert gait.drive(mpc,True,True)
    assert gait.tick == 1 and gait.phase == 'travel'


def test_replant_aborts_on_cumulative_body_drift_across_steps():
    from elesim_sim.robot.go2.home_gait.entry_steps import EntrySteps
    gait, sample, _ = setup_gait()
    held = sample.q[0,LEG_ORDER]
    steps = EntrySteps(sample,sample.feet[0],held,90.)
    sample.pos = sample.pos + [[.031,0.,0.]]
    with pytest.raises(ValueError,match='body sweep'):
        steps.command(sample,None,None)


def test_clockwise_parking_can_move_a_support_foot_off_its_final_target():
    from elesim_sim.robot.go2.foot_workspace import foot_position_body
    from elesim_sim.robot.go2.home_gait.entry_steps import EntrySteps
    gait, sample, _ = setup_gait()
    reference = sample.q[0, LEG_ORDER].reshape(4, 3)
    # Use joint-major feedback from the clockwise D100 parking request.
    offsets = np.array([-.25454, -.18422, -.28346, -.03917, .11434, -.04364,
                        -.03379, -.15364, -.04449, .49537, -.11317, .12414])
    measured = reference + offsets[LEG_ORDER].reshape(4, 3)
    local = gait.ref['feet'] + np.array([foot_position_body(i, measured[i]) -
                                        foot_position_body(i, reference[i]) for i in range(4)])
    sample.rot = Rotation.from_euler('xyz', gait.ref['rpy'][None] + [[-.00568, -.00871, 0]]).inv()
    sample.feet = sample.pos[:, None] + sample.rot.inv().apply(local)[None]
    sample.loads[:] = [82.08, 36.61, 44.88, 25.22]
    targets = sample.pos[0] + Rotation.from_euler('xyz', gait.ref['rpy']).apply(gait.ref['feet'])
    steps = EntrySteps(sample, targets, measured.ravel(), 90.)
    steps.select(sample)
    assert np.linalg.norm(steps.landing[:2] - targets[steps.leg, :2]) > .01
    cop = np.average(sample.feet[0, :, :2], axis=0, weights=sample.loads[0])
    assert steps.tripod(sample.feet[0, :, :2], steps.leg, cop)[0] >= .010


@pytest.mark.parametrize('renewal', ['same', 'expanded', 'missing'])
def test_local_cutoff_survives_command_renewal(renewal):
    gait, sample, commands = setup_gait()
    mpc = Mpc()
    gait.predict_pivot = lambda *args: None
    x, y = sample.pos[0, :2]
    circle = (x, y, .033)
    for tick in range(25):
        gait.receive('right', tick, 'parking', circle)
        gait.drive(mpc, True, True)
    assert commands and gait.phase == 'travel'
    if renewal == 'same':
        sample.pos[0, 1] -= .034
    next_circle = {'same': circle, 'expanded': (x, y, .5), 'missing': None}[renewal]
    gait.receive('right', 25, 'parking', next_circle)
    gait.drive(mpc, True, True)
    assert gait.phase == 'brake'


def test_automatic_brake_circle_delivery_and_expiry():
    now = [0.]
    state = SimulationStateSource(SimMappingConfig(), clock=lambda: now[0], home_gait_enabled=True)
    state.apply_command({'command':'torque_on'})
    target = dict(command='target', source='mobile_manipulation', q=[-.12,0,-.59,.59],
                  go2_vel=[0,-.08,0], home_gait='right', home_gait_segment='park',
                  home_gait_brake_circle=[.01,.25,.033])
    state.apply_target(target)
    assert state.gait_motion()[3:] == ('park', (.01,.25,.033))
    now[0] = .51
    assert state.gait_motion()[:2] == ((0.,0.,0.), None)
    assert state.gait_motion()[-1] is None
    for fields in [dict(home_gait='brake'), dict(home_gait_brake_circle=[0,0,-1]),
                   dict(home_gait_brake_circle=[0,0,float('nan')])]:
        with pytest.raises(ValueError, match="brake circle"):
            MotionCommandRequest.from_payload(dict(target, **fields))


def test_d100_dec07_pivot_plans_inside_remaining_body_sweep():
    from elesim_sim.robot.go2.foot_workspace import foot_position_body
    from elesim_sim.robot.go2.home_gait.entry_steps import EntrySteps, BODY_SWEEP_M

    gait, sample, _ = setup_gait()
    # GPU2 D100 entry at 04:18:57 UTC. Reconstruct world XY with the
    # encoder FK relative to the loaded-Stand contact points.
    nominal = sample.q[0, LEG_ORDER].reshape(4, 3)
    sample.q = sample.q + [[-.073681, -.017227, -.128657, .023834, -.038256, .007838,
                             -.122959, -.284923, .057867, .157889, -.044280, .023340]]
    measured = sample.q[0, LEG_ORDER].reshape(4, 3)
    local = gait.ref['feet'] + np.array([
        foot_position_body(i, measured[i]) - foot_position_body(i, nominal[i])
        for i in range(4)
    ])
    sample.rot = Rotation.from_euler('xyz', gait.ref['rpy'][None] + [[.000558, -.004262, 0.]]).inv()
    sample.pos = sample.pos.copy()
    sample.pos[0, 2] = .318172
    sample.loads[:] = [55.005, 45.724, 45.711, 40.236]
    sample.feet = sample.pos[:, None] + sample.rot.inv().apply(local)[None]
    targets = gait.ref['body'] + Rotation.from_euler('xyz', gait.ref['rpy']).apply(gait.ref['feet'])
    steps = EntrySteps(sample, targets, measured.ravel(), 90.)
    steps.select(sample)
    predicted = steps.body_shift + (steps.landing[:2] - steps.start) / 4
    assert np.linalg.norm(predicted) <= BODY_SWEEP_M
    assert np.linalg.norm(steps.landing[:2] - steps.start) < .070


def test_no_complete_pivot_route_hands_off_before_first_leg_command(monkeypatch):
    from elesim_sim.robot.go2.home_gait.entry_steps import EntrySteps

    gait, sample, commands = setup_gait()
    mpc = Mpc()
    sample.feet = sample.feet.copy()
    sample.feet[0, :2, 0] += .06
    mpc._config = SimpleNamespace(stand_kp=90.)
    mpc._stance_hold = None
    mpc._standing_q = sample.q[0, LEG_ORDER]
    mpc._foot_lower = mpc._foot_upper = None  # no IK should execute
    # One leg is safe, but every sequence leaves the other unsupported.
    tripod = EntrySteps.tripod
    monkeypatch.setattr(EntrySteps, 'tripod', staticmethod(
        lambda xy, leg, cop, offsets=(): tripod(xy, leg, cop, offsets)
        if leg == 0 else (-np.inf, np.zeros(2))))
    gait.receive('cw', 1, 'automatic-d100')
    assert not gait.drive(mpc, True, True)
    assert gait.phase == 'mpc' and mpc.locomotion_stage == 'stand'
    assert not commands and not gait.wrote_legs and gait.tick == 0
    assert 'no complete pivot entry' in gait.reason


def test_tripod_shift_consumes_only_remaining_3d_body_travel():
    from elesim_sim.robot.go2.home_gait.entry_steps import BODY_SWEEP_M, EntrySteps

    feet = np.array([[.2, .1], [.2, -.1], [-.2, .1], [-.2, -.1]])
    cop = np.array([-.02, -.02])
    margin, shift = EntrySteps.tripod(feet, 0, cop)
    assert margin >= .010
    residual = np.r_[.025 * shift / np.linalg.norm(shift), .010]
    margin, shorter = EntrySteps.tripod(feet, 0, cop, (residual,))
    assert margin >= .010 and 0 < np.linalg.norm(shorter) < np.linalg.norm(shift)
    assert np.linalg.norm(residual + np.r_[shorter, 0.]) == pytest.approx(BODY_SWEEP_M)

@pytest.mark.parametrize("velocity,mode", [
    ((0,.35,0),"left"), ((0,-.35,0),"right"),
    ((0,0,.8),"ccw"), ((0,0,-.8),"cw"), ((0,.12,0),None), ((0,0,.4),None),
    ((.12,0,0),None), ((-.12,0,0),None), ((.12,0,.4),None),
])
def test_manual_single_key_dispatch_and_release(velocity,mode):
    state = SimulationStateSource(SimMappingConfig(), home_gait_enabled=True)
    state.apply_command({"command":"torque_on"})
    target = dict(command="target", source="go2_teleop", go2_vel=list(velocity))
    state.apply_target(target)
    assert state.gait_motion()[1] == mode
    state.apply_target(dict(target, go2_vel=[0,0,0]))
    assert state.gait_motion()[1] == ("brake" if mode else None)

@pytest.mark.parametrize("replacement", ["brake", "right"])
def test_manual_entry_withdrawal_releases_leg_writer(replacement):
    gait, _, commands = setup_gait()
    gait.receive("left", 1, "teleop-left")
    gait.phase = "entry"
    gait.mode = "left"
    gait.entry_segment = gait.segment
    gait.wrote_legs = True
    gait.receive(replacement, 2, "teleop-" + replacement)
    mpc = Mpc()
    assert not gait.drive(mpc, True, replacement != "brake")
    assert gait.phase == "landing" and mpc.locomotion_stage == "to_stand"
    assert gait.tick == 0 and not commands

@pytest.mark.parametrize("mode,velocity,source", [
    ("forward",[.8,0,0],"go2_teleop"), ("backward",[-.8,0,0],"go2_teleop"),
    *((f"shift_{d}",[0,0,0],f"teleop-shift_{d}") for d in ("left","right","forward","backward"))
])
@pytest.mark.parametrize("arm_home", [True, False])
def test_transferred_motor_output_and_brake(mode, velocity, source, policy_torch, arm_home):
    torch = policy_torch
    state=SimulationStateSource(SimMappingConfig(),home_gait_enabled=True)
    state.apply_command({"command":"torque_on"})
    state.apply_target(dict(command="target",go2_vel=velocity,source=source))
    _,request,seq,segment,_=state.gait_motion()
    assert request==mode and segment=="teleop-"+mode
    gait,s,commands=setup_gait()
    gait.robot.control_dofs_force=lambda q,**kw:commands.append(q.copy())
    gait.torch=torch
    gait.diagonal_actor=torch.jit.load(str(ROOT/"diagonal_cts.pt")).eval()
    gait.planted_actor=torch.jit.load(str(ROOT/"planted.pt")).eval()
    mpc=Mpc()
    adopted=[]
    mpc.adopt_external_stand=adopted.append
    if mode in ("forward", "backward"):
        # Exercise the original phase-calibrated trajectory in its scripted scope.
        # A stationary fixture cannot supply the dynamics needed by live CTS braking.
        segment = "scripted-" + mode
    for t in range(296):
        gait.receive(request,t,segment)
        gait.drive(mpc,arm_home,any(velocity))
    assert gait.phase=="travel",gait.reason
    assert len(commands)>200 and np.ptp(np.stack(commands),axis=0).max()>1e-5
    for t in range(296,570):
        # Backward Stand waits for the first forefoot to unload and carry
        # weight twice before releasing its partner.
        if mode=="backward" and gait.policy.stand is not None and hasattr(gait.policy.stand,"order"):
            foot=gait.policy.stand.order[0,0]
            s.loads[0,foot] = 0. if 345<=t<351 else 50.
        gait.receive("brake",t,"teleop-brake")
        gait.drive(mpc,arm_home,False)
        if gait.phase=="landing":
            break
    assert gait.reason=="stand",gait.reason
    assert np.isfinite(commands).all()

def test_planted_lateral_matches_transferred_common_stand_trace(policy_torch):
    from pathlib import Path
    path = Path(__file__).resolve().parents[3]/'evidence/generated/planted-left-mirror/common-stand/trace.npz'
    if not path.is_file():
        pytest.skip("optional recorded common-Stand trace is unavailable")
    torch = policy_torch
    with np.load(path) as archive:
        goals=archive["goals"]
    actor=torch.jit.load(str(ROOT/"planted.pt")).eval()
    for lane,mode in enumerate(("shift_left","shift_right")):
        gait,s,commands=setup_gait()
        gait.torch,gait.planted_actor=torch,actor
        gait.mode=mode
        gait.loads.append(s.loads)
        gait.begin(s)
        for t in range(450):
            gait.tick=2*t
            gait.policy.advance(gait,s)
        np.testing.assert_allclose(commands,goals[:,lane,LEG_ORDER],atol=1e-6,rtol=0)

@pytest.mark.parametrize(("mode", "speed"), [("forward", .8), ("backward", -.8)])
def test_manual_straight_uses_live_state_until_release(mode, speed):
    torch = pytest.importorskip("torch")
    gait, sample, commands = setup_gait()
    gait.torch = torch
    gait.diagonal_actor = torch.jit.load(str(ROOT / "diagonal_cts.pt")).eval()
    gait.robot.control_dofs_force = lambda q, **kwargs: commands.append(q.copy())
    mpc = Mpc()
    for tick in range(40):
        gait.receive(mode, tick, "teleop-" + mode)
        gait.drive(mpc, True, True)
    assert gait.phase == "travel"
    np.testing.assert_allclose(gait.policy.velocity, [speed, 0.])
    assert commands and np.isfinite(commands).all()
    gait.receive("brake", 40, "teleop-brake")
    assert gait.manual_straight()  # The selected gait owns braking until handoff.


def test_planted_support_reports_load_and_slip_independently():
    from elesim_sim.robot.go2.home_gait.planted import PlantedShift

    gait, sample, _ = setup_gait()
    gait.mode = 'shift_forward'
    gait.axis = np.array([[1., 0.]])
    gait.side = np.array([[0., 1.]])
    policy = PlantedShift(gait, sample)
    sample.loads[0, 2] = 1.
    sample.feet[0, 1, 0] += .011
    with pytest.raises(ValueError) as exc:
        policy.advance(gait, sample)
    assert 'FR load=50.000N slip=11.000mm low=False slipped=True' in str(exc.value)
    assert 'RL load=1.000N slip=0.000mm low=True slipped=False' in str(exc.value)


def test_fore_aft_release_preserves_supporting_effort_at_switch():
    from elesim_sim.robot.go2.home_gait.planted import PlantedShift

    gait, sample, commands = setup_gait()
    gait.mode = 'shift_backward'
    gait.axis = np.array([[1., 0.]])
    gait.side = np.array([[0., 1.]])
    gait.phase, gait.stop, gait.tick = 'brake', .5, 50
    policy = PlantedShift(gait, sample)
    sample.dq = np.full((1, 12), .03)
    policy.target = sample.q + .05
    # Unsaturated effort for 0.05 rad error at 0.03 rad/s is 20*.05 - .5*.03.
    policy.advance(gait, sample)
    torque = gait.ref['kp'][LEG_ORDER]*(commands[-1]-sample.q[0,LEG_ORDER])
    torque -= gait.ref['kd'][LEG_ORDER]*sample.dq[0,LEG_ORDER]
    np.testing.assert_allclose(torque, np.full(12, .985), atol=1.e-10)
