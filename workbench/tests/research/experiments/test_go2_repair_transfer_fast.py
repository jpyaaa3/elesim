"""Preparation is scoped to one trial and never reuses a force, pose or velocity."""
from contextlib import ExitStack
from types import SimpleNamespace as Obj

import numpy as np
import pytest

from elesim_sim.robot.go2.mpc.payload_model import ArmPayloadCompensator
from workbench.research.experiments.go2_repair_transfer_fast import (
    Preparation, Timers, bind, validate_pair,
)


class Solver:
    def __init__(self):
        self.device = object()
        self.seed = 42
        self.horizon = 12
        self.resets = 0

    def reset(self):
        self.resets += 1
        self._mean = None
        self._key = np.array([0, self.seed], dtype='uint32')
        self._zero_mean = np.zeros((self.horizon, 4, 3), dtype='float32')


def test_live_owner_reset_discards_outgoing_mean_key_and_stale_seed():
    impl = Solver()
    audit = Obj(tick=1)
    p = Preparation(None, impl, lambda: audit.tick)
    with ExitStack() as scope:
        bind(scope, impl, 'reset', p.reset_solver)
        times = Timers(audit)
        bind(scope, impl, 'reset', times.watch('reset'))
        impl.reset()
        origin = impl._key, impl._zero_mean
        for tick in (230, 360):
            audit.tick = tick
            impl._mean, impl._key = object(), object()
            p.transfer(impl.reset)()
            assert not p.entering and impl._mean is None
            assert impl._key is origin[0] and impl._zero_mean is origin[1]
        assert impl.resets == 1 and p.solver_resets == [230, 360]
        assert sorted(times.spans) == [1, 230, 360]
        impl.seed += 1
        p.transfer(impl.reset)()
        assert impl.resets == 2 and impl._key[1] == 43
        with pytest.raises(RuntimeError):
            p.transfer(lambda: (_ for _ in ()).throw(RuntimeError()))()
        assert not p.entering
    assert 'reset' not in vars(impl)
    impl.reset()
    assert impl.resets == 3


def payload():
    link = Obj(idx_local=0, desc=Obj(mass=4.5, inertial_pos=[.01, 0., .08],
                                   inertia=np.diag([.2, .3, .5])))
    robot = Obj(links=[link])
    sample = Obj(entity=robot, pos=np.array([[.1, .2, .3]]), quat=np.array([[1., 0., 0., 0.]]),
                 vel=np.array([[.5, .3, -.1]]), ang=np.array([[0., 0., .2]]))
    return ArmPayloadCompensator(robot), sample


def test_payload_only_reuses_static_properties_and_one_same_tick_observation():
    arm, state = payload()
    origin = arm.measure(dt=.01, snapshot=state)
    properties = arm._properties
    p = Preparation(Obj(_dt=.01, _payload=arm), None, lambda: 233)
    reset = p.reset_payload(arm.reset)
    p.transfer(reset)()
    assert arm._properties is properties and arm._previous_com_world is None
    assert p.static_reuse == [233]
    p.solver_resets.append(233)
    measure = p.measure(arm.measure)
    preview = measure(snapshot=state, include_inertia=False)
    assert preview.inertia_world is None and arm._previous_com_world is None
    measured = measure(dt=.01, snapshot=state)
    assert p.sample_reuse == [233]
    for key in ('com_world', 'vel_world', 'inertia_world'):
        np.testing.assert_array_equal(getattr(measured, key), getattr(origin, key))
    np.testing.assert_array_equal(arm._previous_com_world, measured.com_world)
    reset()
    assert arm._properties is None and not arm._properties_ready


def test_pose_delta_fallback_and_alternate_packets_stay_live():
    arm, state = payload()
    arm.measure(dt=.01, snapshot=state)
    p = Preparation(Obj(_dt=.01, _payload=arm), None, lambda: 233)
    p.solver_resets.append(233)
    measure = p.measure(arm.measure)
    state.pos[0, 0] += .01
    state.vel[:] = state.ang[:] = 0.
    measure(snapshot=state, include_inertia=False)
    np.testing.assert_allclose(measure(dt=.01, snapshot=state).vel_world, [1., 0., 0.])
    state.vel.fill(1.)
    measure(snapshot=state, include_inertia=False)
    alternate = Obj(**vars(state))
    alternate.vel = np.full((1, 3), .5)
    np.testing.assert_array_equal(measure(dt=.01, snapshot=alternate).vel_world, [.5]*3)
    assert not p.sample_reuse


def test_output_parity_refuses_a_single_changed_force(tmp_path):
    a, b = tmp_path/'a.npz', tmp_path/'b.npz'
    fields = ('rows', 'arm0', 'stand', 'mu', 'write', 'source', 'infer', 'phase', 'stage',
              'finish', 'history', 'fault', 'packet_error', 'pins')
    data = {name: np.zeros(3) for name in fields}
    np.savez(a, **data)
    np.savez(b, **data)
    assert validate_pair(a, b) == ''
    data['write'][1] += np.finfo(float).eps
    np.savez(b, **data)
    assert validate_pair(a, b) == 'write'
