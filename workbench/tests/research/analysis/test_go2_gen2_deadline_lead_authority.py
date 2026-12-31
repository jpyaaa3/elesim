import numpy as np
import pytest

from workbench.research.analysis import go2_gen2_deadline_lead_authority as lead


def sample(start=4, leg=1):
    obs = np.zeros((32,52))
    target = np.zeros((32,50))
    obs[start-1,:3] = [.8,0.,.8]
    obs[:,12:16] = 30.
    obs[start-1:,12+leg] = 5.
    return obs,target


@pytest.mark.parametrize("leg", (0,1))
def test_trigger_uses_only_two_samples_and_a_zero_learned_foot(leg):
    obs, target = sample(4,leg)
    obs[3,12+leg] = 5.01
    obs[5,13-leg] = 7.
    target[8,14+leg+8] = 1.e-11
    target[10,15-leg] = .001
    assert lead.trigger(obs,target,4) == (10,leg)
    obs[11:] = 0.
    assert lead.trigger(obs,target,4) == (10,leg)


def test_start_window_and_clock():
    obs,target = sample()
    obs[3:11,13] = 10.
    assert lead.trigger(obs,target,4) == (12,1)
    obs[11,13] = 10.
    assert lead.trigger(obs,target,4) is None
    obs,target = sample(5)
    assert lead.trigger(obs,target,5) == (6,1)
    obs[4,0] = -.8
    assert lead.trigger(obs,target,5) is None


@pytest.mark.parametrize("touch,ticks,before", [(5,1,0), (6,1,1), (9,3,2), (10,3,3), (28,12,12)])
def test_measurement_clock_excludes_the_last_low_sample_write(monkeypatch,touch,ticks,before):
    obs,target = sample()
    obs[touch,13] = 5.1
    monkeypatch.setattr(lead, "relative_height", lambda _:np.zeros(2))
    data = lead.opportunity(obs,target,4)
    assert data == dict(leg=1,begin=0,contact=touch-4,updates=ticks,before_speed=before,rise=0.)


def test_uncertain_contact_is_not_zero_delay():
    obs,target = sample()
    assert lead.opportunity(obs,target,4) == dict(leg=1,begin=0,contact=None)


def test_direct_and_applied_signals_are_separate_from_unit_gain(monkeypatch):
    obs,target = sample()
    obs[:,13] = 7.
    basis = np.zeros(12)
    basis[3] = 1.
    monkeypatch.setattr(lead.brake,"_basis",lambda _:basis)
    target[4,3] = .1
    target[4:8:2,15] = .001
    target[6,14] = .001
    assert lead.front_counts(obs,target,4) == dict(low=12,high=12,basis=0,direct=1,applied=2,support=1)
