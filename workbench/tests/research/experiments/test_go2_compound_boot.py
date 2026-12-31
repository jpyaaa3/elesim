"""Numerical contracts for the independent servo and contact calibration."""
from types import SimpleNamespace

import numpy as np
import pytest

from workbench.research.experiments.go2_compound_boot import (
    FEET, IndependentStand, ServoSettings, _forces, _tripwire, check_response, set_foot_friction,
    read_foot_friction,
)


class Foot:
    def __init__(self, name, idx):
        self.name, self.idx = name, idx
        self.geoms = [self]
        self.mu = .8

    def set_friction(self, mu):
        self.mu = mu

    def get_friction(self):
        return np.array(self.mu)


def test_readback_requires_every_geometry_and_excludes_arm():
    links = {name: Foot(name, i) for i, name in enumerate((*FEET, 'housing'))}
    robot = SimpleNamespace(get_link=links.__getitem__)
    np.testing.assert_allclose(set_foot_friction(robot, .8, .95), [.76]*4)
    assert links['housing'].mu == .8
    links['FL_foot'].mu = .8
    with pytest.raises(AssertionError):
        read_foot_friction(robot,[.76]*4)
    assert links['FL_foot'].mu == .8
    links['FR_foot'].geoms.append(Foot('stuck', 7))
    with pytest.raises(AssertionError):
        set_foot_friction(robot, .8, .95)
    links['FR_foot'].geoms.clear()
    with pytest.raises(RuntimeError):
        set_foot_friction(robot, .8, .95)
    with pytest.raises(ValueError):
        set_foot_friction(robot, .8, float('nan'))


def test_forces_filter_padding_and_select_foot_side():
    links = [Foot(n, i) for i, n in enumerate(FEET)]
    contacts = dict(link_a=[0, 9, 2, 3, 0], link_b=[9, 1, 9, 9, 9],
                    force_a=[[1, 0, 10], [-1, 0, -10], [1, 0, 10], [1, 0, 10], [123, 0, 0]],
                    valid_mask=[True, True, True, True, False])
    robot = SimpleNamespace(get_contacts=lambda **kwargs: contacts)
    np.testing.assert_array_equal(_forces(robot, None, links), [[1, 0, 10]]*4)


def test_probe_requires_loaded_response_beyond_nominal_noise():
    forces = np.zeros((5, 7, 4, 3))
    forces[..., 2] = 38
    forces[1, ..., 0] = .01
    forces[2, ..., 0] = .02
    forces[3, ..., 0] = .05
    forces[4, 2, 2] = [10, 0, 0]
    report = check_response([1., 1., .95, 1.05, 1.07], forces)
    assert report['effective'] == [False, True, False]
    assert report['common_loaded_samples'] == 27
    with pytest.raises(ValueError):
        check_response([1., 1., .95, 1.05, 1.07], 0*forces)


def test_solver_attempt_is_named_and_aborts_even_through_imported_alias():
    class Predictor:
        def dispatch(self):
            pass

    alias = Predictor
    attempts = []
    instance = alias()
    _tripwire(Predictor, '__init__', attempts)
    _tripwire(Predictor, 'dispatch', attempts)
    with pytest.raises(RuntimeError):
        alias()
    with pytest.raises(RuntimeError):
        instance.dispatch()
    assert attempts == ['Predictor.__init__', 'Predictor.dispatch']


def test_position_servo_cannot_walk_or_dispatch_prediction():
    writes = []
    robot = SimpleNamespace(set_dofs_kp=lambda *a, **kw: None, set_dofs_kv=lambda *a, **kw: None,
                            control_dofs_position=lambda q, dofs_idx_local: writes.append((q, dofs_idx_local)))
    indices = list(range(6, 18))
    q = [.1, .8, -1.5, -.1, .8, -1.5, .1, 1., -1.5, -.1, 1., -1.5]
    settings = ServoSettings(.8, .01, .1, .2, 80, 4)
    stand = IndependentStand(robot, indices, q, settings, [])
    assert not hasattr(stand, '_solver')
    for _ in range(180):
        stand.set_planar_velocity(0., 0., 0.)
        stand.step()
    assert stand.locomotion_stage == 'stand' and len(writes) == 180
    np.testing.assert_array_equal(writes[-1][0], q)
    assert writes[-1][1] == indices
    with pytest.raises(RuntimeError):
        stand.set_planar_velocity(.8, 0, .8)
    stand.attempts.append('forbidden')
    with pytest.raises(RuntimeError):
        stand.step()
