"""Exercise the real controller methods with synthetic sensors and a CPU leg recorder."""
from contextlib import ExitStack
from importlib.util import find_spec
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from workbench.research.experiments.go2_robust_handover_gains import LegGains, jobs


class Recorder:
    legs = list(range(6, 18))

    def __init__(self):
        self.calls = []
        self.last = {}
        self.fail = False

    def record(self, name, value, indices):
        assert list(indices) == self.legs
        self.calls.append(name)
        self.last[name] = value.copy()

    def set_dofs_damping(self, value, *, dofs_idx_local):
        self.record('damp', value, dofs_idx_local)

    def set_dofs_kp(self, value, *, dofs_idx_local):
        self.record('kp', value, dofs_idx_local)

    def set_dofs_kv(self, value, *, dofs_idx_local):
        if self.fail and not np.any(value):
            raise RuntimeError('failed kv')
        self.record('kv', value, dofs_idx_local)


def test_error_and_partial_sequence_keep_preceding_pairs():
    robot = Recorder()
    gains = LegGains(robot.legs, lambda: 0)
    kp, kv = gains.setter(0)(robot.set_dofs_kp), gains.setter(1)(robot.set_dofs_kv)

    @gains.watch(6)
    def enter(partial):
        for value in (7., 2., 0.):
            kp(np.full(12, value), dofs_idx_local=robot.legs)
            if partial and value == 2.:
                raise ValueError('partial')
            kv(np.full(12, value), dofs_idx_local=robot.legs)

    with pytest.raises(ValueError, match='partial'):
        enter(True)
    np.testing.assert_array_equal(robot.last['kp'], 2.)
    np.testing.assert_array_equal(robot.last['kv'], 7.)
    robot.fail = True
    with pytest.raises(RuntimeError, match='failed kv'):
        enter(False)
    np.testing.assert_array_equal(robot.last['kp'], 0.)
    np.testing.assert_array_equal(robot.last['kv'], 2.)
    assert not (gains.events or gains.calls or gains.expected)


def test_gain_plan_has_same_public_warm_actor():
    plan = [dict(name=f'study-Gains-four-{k}-1214001-primed', prime_actor=True,
                 profile='four', key=k, edges=[210, 260, 310, 360], seed=1214001, n=410,
                 path='project', go2_overlay='reader', mu=1., tail=220, film=True,
                 brake=dict(mode='transfer', power=4.5) if k == 'WQ' else 'transfer')
            for k in ('WQ', 'SE')]
    assert jobs(plan) == ('reader', [(c, {}) for c in plan])
    for change in (dict(prime_actor=False), dict(n=401), dict(mu=1.2)):
        with pytest.raises(ValueError):
            jobs([dict(plan[0], **change), plan[1]])


def record_transfer(fold, sign):
    from elesim_sim.robot.go2.pympc_controller import PyMpcGenesisController
    from elesim_sim.robot.go2.home_gait.controller import ROOT
    from workbench.research.experiments.go2_repair_transfer_control import (
        Go2Command, Release, Sample, SharedGait, SupportedTransfer)

    class Control:
        _set_stand_actuation = PyMpcGenesisController._set_stand_actuation
        _config = SimpleNamespace(joint_damping=.2, stand_kp=80., stand_kv=4.)
        _contact_gait = SimpleNamespace(confirmed=np.ones(4, dtype=bool))
        _tau_hold = np.arange(12, dtype=float)
        _walking_recovery = _settling = False
        fault_reason = ''
        locomotion_stage = 'walk'

        def _normal_contact_forces(self):
            return np.array([40., 0., 0., 40.])

        def set_command(self, command):
            self._cmd = command

    controller = Control()
    gait = object.__new__(SharedGait)
    gait.repair = True
    gait.clear()
    gait.style = 'loaded'
    gait.phase = 'mpc'
    gait.robot = robot = controller._entity = Recorder()
    gait.indices = controller._leg_dof_idxs = robot.legs
    gait.data = {}
    for stem in ('loaded_stand', 'diagonal_brake'):
        with np.load(ROOT/(stem+'.npz'), allow_pickle=False) as table:
            gait.data[stem] = dict(table)
    gait.ref = gait.data['loaded_stand']
    name = 'forward' if sign > 0 else 'backward'
    gait.receive(name, 1, 'teleop-'+name)
    v = np.array([sign*.8, 0., 0.])
    gait.transfer.command = controller._cmd = Go2Command(*v)
    sample = Sample(np.array([[0., 0., .30]]), Rotation.identity(1), v[None], np.zeros((1, 3)),
                    np.zeros((1, 12)), np.zeros((1, 12)), np.zeros((1, 4, 3)),
                    controller._normal_contact_forces()[None])
    gait.sample = lambda: sample
    release = Release(gait, np.zeros(12), 'transfer', False)
    gains = LegGains(robot.legs, lambda: 98)
    with ExitStack() as scope:
        if fold:
            gains.attach(scope, robot, SupportedTransfer, release)
        gait.transfer.wait = 7
        assert gait.transfer.enter(gait, controller, name) and not robot.calls
        assert gait.phase == 'mpc' and not gains.events
        gait.transfer.wait = 9
        assert gait.transfer.enter(gait, controller, name)
        assert gait.phase == 'travel' and gait.transfer.prepared
        initial = robot.last.copy()
        assert release.begin(gait, controller, v, sample)
        assert gait.phase == 'brake'
    assert not (gains.calls or gains.expected)
    assert 'set_dofs_kp' not in vars(robot) and 'begin' not in vars(release)
    return initial, robot.last, robot.calls, gains.events


@pytest.mark.skipif(find_spec('torch') is None, reason='the deployed diagonal gait imports Torch')
@pytest.mark.parametrize('sign', [1, -1])
def test_manual_straight_and_release(sign):
    base, folded = record_transfer(False, sign), record_transfer(True, sign)
    for before, after in zip(base[:2], folded[:2], strict=True):
        assert before.keys() == after.keys() == {'kp', 'kv', 'damp'}
        for name in before:
            assert before[name].tobytes() == after[name].tobytes()
    assert base[2] == ['damp']+['kp', 'kv']*3+['damp']+['kp', 'kv']*2
    assert folded[2] == ['damp', 'kp', 'kv']*2
    assert folded[3] == [(98, 6, 2), (98, 4, 2)]
