"""Unit tests for manual handover ownership, cadence and feedback framing."""
from pathlib import Path
from types import SimpleNamespace as Obj
from unittest.mock import Mock

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from elesim_sim.robot.go2.home_gait.controller import Sample
from elesim_sim.robot.go2.home_gait.equations import LEG_ORDER, STAND_Q
from elesim_sim.robot.go2.locomotion.types import Go2Command
from elesim_sim.simulation.genesis.control_state import EntityControlState
from workbench.research.experiments.go2_repair_transfer import cases, packet_error, schedule
from workbench.research.experiments.go2_repair_transfer_control import (
    Intent, ManualControl, Release, SharedGait, SupportedTransfer, SupportView, TrailingStep, equivalent_action,
    predict_intent, sample_packet, set_intent,
)


def plans(**extra):
    opts = dict(paths=['mpc', 'mixed'], seeds=None, keys=None, stress=None, profiles=None,
                novel=None, brake='transfer', film=False)
    opts.update(extra)
    return list(cases(Obj(**opts)))


def gait_state():
    robot = Mock()
    robot.get_link.return_value.idx_local = 2
    pos = np.arange(15, dtype=float).reshape(5, 3)/100.
    pos[2, 2] = .33
    orientation = Rotation.from_euler('xyz', [[0., 0., 0.], [0., 0., 1.],
                [.03, -.02, .45], [0., 0., .5], [.02, .01, .03]])
    vel = np.arange(15, dtype=float).reshape(5, 3)/10.
    q = np.linspace(-.2, .2, 24)
    state = EntityControlState(robot, pos, orientation.as_quat()[:, [3, 0, 1, 2]],
            vel, vel*.2, q, 2.*q, np.zeros((5, 3)))
    g = SharedGait.__new__(SharedGait)
    g.robot = robot
    g.foot_ids = [0, 1, 3, 4]
    g.indices = list(range(8, 20))
    g.repair = True
    g.clear()
    g.solved_loads = np.array([[100., 0., 0., 90.]])
    return g, state, orientation


def test_original_twenty_four_and_consecutive_release():
    raw = plans()
    assert len(raw) == len(set(c['name'] for c in raw)) == 24
    for case in raw:
        cmd, sequence = schedule(case)
        n = case['n']
        assert len(sequence) == n+221
        assert np.all(cmd[:n, 0] == (.8 if case['key'] == 'WQ' else -.8))
        assert not cmd[n:].any()
        assert np.array_equal(np.where(np.diff(cmd[:, 2]))[0]+1, case['edges']+[n])
        if case['profile'] != 'original':
            assert np.sum(cmd[:n, 2] == 0.) == 100


def test_reserved_only_when_explicit_and_never_mixed_with_tuning(tmp_path):
    file = tmp_path/'dummy.json'
    file.write_text('{"handover": [' + ','.join(
          '{"key":"WQ","n":400,"seed":'+str(seed)+',"edges":[209,324]}' for seed in range(4))+']}')
    assert all(c['profile'] == 'novel2' for c in plans(novel=file, paths=['repair']))
    with pytest.raises(ValueError):
        plans(novel=file, seeds=[22])


def test_early_brake_can_be_limited_to_forward_without_changing_schedule():
    before = plans(paths=['repair'])
    after = plans(paths=['repair'], forward_power=4.5)
    for old, new in zip(before, after):
        np.testing.assert_array_equal(schedule(old)[0], schedule(new)[0])
        if new['key'] == 'WQ':
            assert new['brake'] == {'mode': 'transfer', 'power': 4.5}
        else:
            assert new == old
    with pytest.raises(ValueError):
        plans(backward_power=10.)


def test_lease_expiry_cancellation_reissue_and_retention():
    q = Intent()
    for i in range(50):
        vector, req = q.receive(4 if i == 0 else 2, [.8, 0., .8 if i else 0.])
        assert req == 'forward' and vector[2] == 0. and not q.expired
    assert not q.receive(4, [.8, 0., 0.])[0].any()
    assert q.expired and q.receive(5, [-.8, 0., 0.])[1] == 'backward'
    assert q.receive(6, [0., 0., 0.])[1] == 'brake'
    assert q.receive(7, [-.8, 0., 0.])[1] == 'backward'
    for case in plans(paths=['repair'], stress=['cancel', 'expiry', 'failure']):
        cmd, sequence = schedule(case)
        lease = Intent()
        actual = [lease.receive(int(i), cmd[i])[0] for i in sequence]
        np.testing.assert_array_equal(actual, cmd)
        assert lease.expired == (case['profile'] == 'expiry')
    retain = Intent(True)
    assert retain.receive(0, [.8, 0., .8])[1] == 'brake'
    assert retain.receive(1, [.8, 0., 0.])[1] == 'brake'
    assert retain.receive(2, [-.8, 0., 0.])[1] == 'backward'
    retain.receive(3, [0., 0., 0.])
    assert retain.receive(4, [.8, 0., 0.])[1] == 'forward'


def test_packet_matches_authored_frames_and_is_never_reused_on_failure():
    gait, state, orientation = gait_state()
    loads = gait.solved_loads
    s = sample_packet(gait, state, loads)
    assert s.loads is loads
    np.testing.assert_array_equal(s.q[0, LEG_ORDER], state.position[gait.indices])
    np.testing.assert_array_equal(s.dq[0, LEG_ORDER], state.velocity[gait.indices])
    np.testing.assert_allclose(s.omega[0], orientation[2].inv().apply(state.ang[2]))
    foot = gait.foot_ids
    np.testing.assert_allclose(s.feet[0], state.pos[foot]+orientation[foot].apply([-.002, 0., 0.]))
    np.testing.assert_array_equal(packet_error(state, gait, s, sample_packet), [1.]+[0.]*7)
    gait.sensor_dtype = np.dtype('float32')
    native = sample_packet(gait, state, loads)
    assert native.q.dtype == native.dq.dtype == native.pos.dtype == np.float32
    np.testing.assert_array_equal(native.dq[0, LEG_ORDER]*.05, state.velocity[gait.indices].astype('f')*.05)
    def drive(frame):
        assert frame is state and gait.sample() is gait.sample()
        raise RuntimeError('failure')
    with pytest.raises(RuntimeError):
        gait.step(Obj(step=drive), state)
    assert gait.snapshot is gait.sampled is None
    with pytest.raises(ValueError):
        sample_packet(gait, state, loads*np.nan)
    gait.robot = Mock()
    with pytest.raises(ValueError):
        sample_packet(gait, state, loads)


def test_supported_exit_vetoes_stale_diagonal_without_relaxing_mpc_checks():
    gait, state, _ = gait_state()
    t = gait.transfer
    assert isinstance(t, SupportedTransfer)
    gait.phase, gait.mode = 'travel', 'backward'
    gait.receive('brake', 1, 'teleop-brake')
    t.command = Go2Command(-.8, 0., -.8)
    t.previous = np.arange(12)
    c = Obj(_dt=.01, _config=Obj(gait_hz=2.2), take_running_gait=Mock(return_value=False),
            _normal_contact_forces=lambda: gait.solved_loads[0])
    t.age = np.array([22, 0, 0, 16])
    for _ in range(5):
        assert t.exit(gait, c, sample_packet(gait, state, gait.solved_loads)) is None
    assert t.deferred == 5 and t.wait == 5 and not c.take_running_gait.called
    gait.solved_loads = np.array([[0., 125., 80., 0.]])
    sample = sample_packet(gait, state, gait.solved_loads)
    assert t.exit(gait, c, sample) is None and gait.phase == 'travel'
    c.take_running_gait.return_value = True
    assert t.exit(gait, c, sample) is True and gait.phase == 'mpc'
    c.take_running_gait.assert_called_with(t.load, sample, t.previous, t.command)
    assert len(t.load) == 4 and t.wait == 0


def test_incoming_pair_needs_existing_confirmation_and_bearing():
    # One old hind leg still contributes 76 N. Two confirmed feet alone
    # cannot certify that the next support has taken the load.
    before = np.array([0., 73., 50., 76.])
    after = np.array([0., 121., 81., 24.])
    loads = Mock(side_effect=[before, after, after])
    raw = np.ones(4, dtype=bool)
    c = Obj(_normal_contact_forces=loads, _contact_gait=Obj(confirmed=raw))
    state = object()
    denied = SupportView(c, state, True)
    assert not denied._contact_gait.confirmed.any()
    assert raw.all()
    np.testing.assert_array_equal(denied._normal_contact_forces(), before)
    loads.assert_called_once_with(snapshot=state)
    confirmed = SupportView(c, state, True)._contact_gait.confirmed
    assert np.array_equal(confirmed, [False, True, True, False])
    raw[1] = False
    incomplete = SupportView(c, state, True)._contact_gait.confirmed
    assert not incomplete[[1, 2]].all()


def test_staged_gains_preserve_force_damping_and_seed_only_measured_yaw():
    g, state, _ = gait_state()
    g.style = 'turn'
    g.phase, g.mode = 'travel', 'backward'
    g.receive('brake', 55, 'teleop-brake')
    g.transfer.command = Go2Command(-.8, 0., -.8)
    g.transfer.prepared = True
    g.transfer.previous = np.zeros(12)
    g.transfer.load.extend([g.solved_loads[0]]*3)
    c = Obj(_dt=.01, _config=Obj(gait_hz=2.2), take_running_gait=Mock(return_value=True),
            _command_shaper=Obj(current=None), _normal_contact_forces=lambda: g.solved_loads[0])
    s = sample_packet(g, state, g.solved_loads)
    s.omega[0, 2] = -.33
    assert g.transfer.exit(g, c, s) is True
    assert c._torque_mode_active and c._swing_damping_mask.all()
    assert c._command_shaper.current == Go2Command(-.8, 0., -.33)
    assert not g.transfer.prepared and not g.robot.control_dofs_force.called


@pytest.mark.parametrize('style', ['outside', 'catch', 'wrench'])
def test_reverse_mppi_waits_for_outside_pair_and_compensates_only_loaded_damping(style):
    g, state, _ = gait_state()
    g.style, g.phase, g.mode = style, 'travel', 'backward'
    g.receive('brake', 55, 'teleop-brake')
    g.transfer.command = Go2Command(-.8, 0., -.8)
    g.transfer.previous = np.zeros(12)
    g.solved_loads = np.array([[5., 104., 80., 9.]])
    mask = np.array([True, False, False, True])
    c = Obj(_dt=.01, _config=Obj(gait_hz=2.2, leg_kv_damping=1.),
            take_running_gait=Mock(return_value=True), _entry_effort=np.zeros(12),
            _contact_gait=Obj(confirmed=mask), _normal_contact_forces=lambda: g.solved_loads[0])
    s = sample_packet(g, state, g.solved_loads)
    for _ in range(6):
        assert g.transfer.exit(g, c, s) is None
    assert g.transfer.deferred == 6 and not c.take_running_gait.called
    s.loads[0] = [108., 10., 8., 72.]
    assert g.transfer.exit(g, c, s) is True
    assert c.take_running_gait.call_count == 1
    np.testing.assert_allclose(c._entry_effort,
            np.repeat(mask, 3)*s.dq[0, LEG_ORDER]*(style == 'wrench'))


@pytest.mark.parametrize('sign', [-1, 1])
def test_trailing_pair_only_moves_after_real_bearing_and_has_bounded_lifetime(sign):
    root = Path(__file__).resolve().parents[4]
    with np.load(root/'payload/runtime/docker/sim/app/elesim_sim/robot/go2/home_gait/loaded_stand.npz') as f:
        ref = dict(f)
    step = TrailingStep(ref)
    rot = Rotation.from_euler('xyz', ref['rpy'][None]).inv()
    pos = ref['body'][None]
    local = ref['feet'].copy()
    local[[1, 2], 0] -= .12*sign
    sample = Sample(pos, rot, np.zeros((1, 3)), np.zeros((1, 3)), ref['joints'][None],
                    np.zeros((1, 12)), (rot.inv().apply(local)+pos)[None],
                    np.array([[100., 0., 0., 90.]]))
    demand = np.linspace(-3., 4., 12)
    assert step.correct(sample, sign, 0, demand) is demand
    changes = np.array([step.correct(sample, sign, age, demand)-demand for age in range(1, 17)])
    assert np.isfinite(changes).all() and 0. < np.max(abs(changes)) <= 10.+1.e-12
    assert not changes.reshape(16, 3, 4)[:, :, [0, 3]].any()
    assert step.age == 16 and step.correct(sample, sign, 17, demand) is demand
    late = TrailingStep(ref)
    for age in (9, 10, 11):
        assert late.correct(sample, sign, age, demand) is demand
    assert late.age == -1


def test_steering_acts_only_on_live_support_wait_and_does_not_change_input():
    g, state, _ = gait_state()
    sample = sample_packet(g, state, g.solved_loads)
    g.style, g.phase = 'turn', 'travel'
    g.receive('brake', 2, 'teleop-brake')
    g.transfer.command = Go2Command(-.8, 0., -.8)
    g.transfer.wait = 1
    original = np.array([[-.85, .03, .01]])
    observe = predict_intent(lambda gait, s, cmd, mirror: cmd)
    assert observe(g, sample, original, False)[0, 2] == -.8 and original[0, 2] == .01
    g.phase = 'brake'
    assert observe(g, sample, original, False) is original
    g.phase = 'travel'
    g.transfer.wait = 0
    assert observe(g, sample, original, False) is original


def test_neutral_brake_and_pending_cancellation_cannot_trigger_running_exit():
    gait, state, _ = gait_state()
    gait.mode, gait.phase = 'forward', 'travel'
    gait.receive('brake', 8, 'teleop-brake')
    c = Mock()
    c._normal_contact_forces.return_value = gait.solved_loads[0]
    gait.transfer.wait = 15
    s = sample_packet(gait, state, gait.solved_loads)
    assert gait.transfer.exit(gait, c, s) is False
    assert gait.transfer.wait == 0 and not c.take_running_gait.called
    owner = Obj(_home_gait=gait, set_planar_velocity=Mock())
    set_intent(owner, [.8, 0., .8])
    assert gait.transfer.command == Go2Command(.8, 0., .8)
    owner.set_planar_velocity.assert_called_once_with(.8, 0., .8)
    gait.receive('forward', 9, 'teleop-forward')
    assert gait.transfer.exit(gait, c, s) is False


def test_one_writer_after_solver_failure_and_no_stale_snapshot():
    gait, state, _ = gait_state()
    controller = Obj(read_walk_snapshot=lambda: state)
    audit = Obj(owner=0)
    def failed(snapshot):
        assert snapshot is state
        audit.owner = 1
        controller.fault_reason = 'solver fault'
        gait.robot.control_dofs_position(np.zeros(12), dofs_idx_local=gait.indices)
    mpc = Obj(_controller=controller, _home_gait=gait, step=failed, set_planar_velocity=Mock())
    driver = ManualControl(mpc, gait, 'shared', np.zeros(12), 'transfer')
    driver.command(1, [.8, 0., .8])
    driver.step(audit)
    assert audit.owner == 1 and controller.fault_reason
    assert gait.snapshot is None and gait.robot.control_dofs_position.call_count == 1
    gait.robot.control_dofs_force.assert_not_called()


def test_release_frames_derive_from_actual_effort_and_do_not_mutate_walking_actor():
    gait, state, _ = gait_state()
    root = Path(__file__).resolve().parents[4]
    with np.load(root/'payload/runtime/docker/sim/app/elesim_sim/robot/go2/home_gait/loaded_stand.npz') as f:
        gait.ref = dict(f)
    s = sample_packet(gait, state, gait.solved_loads)
    effort = np.linspace(-4., 8., 12)
    action = equivalent_action(s, effort)
    demand = 20.*(STAND_Q[LEG_ORDER]+.25*action[0]-s.q[0, LEG_ORDER])-.5*s.dq[0, LEG_ORDER]
    np.testing.assert_allclose(demand, effort)
    release = Release(gait, STAND_Q[LEG_ORDER], 'transfer', False)
    gait.phase = 'mpc'
    c = Obj(fault_reason='', _walking_recovery=False, _settling=False, locomotion_stage='walk',
            _torque_mode_active=True, _tau_hold=effort, _set_stand_actuation=Mock(), set_command=Mock())
    vector = np.array([-.8, 0., -.8])
    assert not release.begin(gait, c, vector, s)
    for _ in range(5):
        release.observe(s, vector, effort)
    np.testing.assert_allclose(release.actor.frames[0, -1, -12:], action[0], rtol=1.e-6)
    assert not gait.action.any() and not gait.frames.any()
    assert release.begin(gait, c, vector, s)
    c.set_command.assert_called_once_with(Go2Command())
    assert release.elapsed == 0 and release.phase == 'ramp' and gait.phase == 'brake'
    np.testing.assert_array_equal(release.blend.previous, effort)
    assert c._prediction is None
    gait.robot.control_dofs_position.assert_not_called()
    gait.robot.control_dofs_force.assert_not_called()


def test_release_adopts_after_measured_stand_with_one_write_every_tick(monkeypatch):
    import elesim_sim.robot.go2.home_gait as home_gait
    gait, _, _ = gait_state()
    root = Path(__file__).resolve().parents[4]
    with np.load(root/'payload/runtime/docker/sim/app/elesim_sim/robot/go2/home_gait/loaded_stand.npz') as f:
        gait.ref = ref = dict(f)
    gait.phase = 'mpc'
    rot = Rotation.from_euler('xyz', ref['rpy'][None]).inv()
    pos = ref['body'][None]
    sample = Sample(pos, rot, np.zeros((1, 3)), np.zeros((1, 3)), ref['joints'][None],
                    np.zeros((1, 12)), (rot.inv().apply(ref['feet'])+pos)[None],
                    np.array([[60., 60., 35., 35.]]))
    assert gait.in_stand(sample)
    controller = Obj(fault_reason='', _walking_recovery=False, _settling=False, locomotion_stage='walk',
            _torque_mode_active=True, _tau_hold=np.zeros(12), _set_stand_actuation=Mock(),
            set_command=Mock(), adopt_external_stand=Mock())
    actor = Obj(predict=Mock())
    monkeypatch.setattr(home_gait, 'diagonal', actor, raising=False)
    release = Release(gait, STAND_Q[LEG_ORDER], 'transfer', False)
    cmd = np.array([.8, 0., .8])
    for _ in range(5):
        release.observe(sample, cmd, np.zeros(12))
    assert release.begin(gait, controller, cmd, sample)
    for i in range(120):
        sample.world_velocity[0, 0] = .40 if 24 <= i < 28 else 0.
        release.step(gait, controller, sample)
        assert gait.robot.control_dofs_force.call_count+gait.robot.control_dofs_position.call_count == i+1
        if release.phase == 'adopted':
            break
    assert release.quiet == 12 and release.phase == 'adopted' and gait.phase == 'mpc'
    assert controller.adopt_external_stand.call_count == 1
    assert gait.robot.control_dofs_force.call_count == 28
    assert actor.predict.call_count == 15
