"""Check that the timestamp, acquisition and contact paths stay separate."""
from dataclasses import dataclass
from types import SimpleNamespace
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from workbench.research.experiments.go2_observation_lead import (
    ObservationLead, StampedSensor, placement_classes)
from workbench.research.experiments.go2_compound_domains import Sensor
from workbench.research.analysis.go2_observation_lead import audit


@dataclass
class Sample:
    pos: np.ndarray
    rot: Rotation
    world_velocity: np.ndarray
    omega: np.ndarray
    q: np.ndarray
    dq: np.ndarray
    loads: np.ndarray
    feet: np.ndarray

    @property
    def rpy(self):
        return self.rot.inv().as_euler('xyz')


@pytest.mark.parametrize('delay',(0,1,2))
@pytest.mark.parametrize('mode',('landing','both'))
def test_sensor_prefix_and_replay(delay,mode):
    sensor = StampedSensor(Sensor(dict(delay=delay,gyro_sigma=.007,noise_seed=1)))
    sink = ObservationLead(mode)
    seq=[]
    for k in range(51):
        inputs=Sample(np.array([[k,2.,.31]],dtype=np.float32),Rotation.from_rotvec([[.013*k,.09,.07]]),
                      np.array([[.2,.1,.1]],dtype=np.float32),np.array([[.11,-.35,.7]]),
                      np.ones((1,12),np.float32),np.ones((1,12),np.float32)*12,np.arange(4),np.arange(12))
        s=sensor.observe(k,inputs)
        assert sensor.capture_tick==max(0,k-delay)==s.pos[0,0]
        predicted=sink.estimate(k,sensor.capture_tick,s,12)
        assert predicted.loads is s.loads and predicted.feet is s.feet
        changed=delay==2 and k>1 and (mode=='both' or k>=36)
        assert (predicted is not s)==changed
        if changed:
            np.testing.assert_allclose(predicted.q,s.q+.1)
            np.testing.assert_allclose(predicted.pos,s.pos+.01*s.world_velocity)
        seq.append(np.concatenate([a.ravel() for a in
                  (s.pos,s.rpy,s.loads,s.world_velocity,s.omega,s.q,s.dq,s.feet)]))
    if delay==2:
        log=sink.export()['lead_trace']
        assert audit(np.asarray(seq),np.zeros((51,59)),log,12,mode)['max_input_error']<1.e-10
        log[41,10]+=.01
        with pytest.raises(AssertionError):
            audit(np.asarray(seq),np.zeros((51,59)),log,12,mode)


def test_no_contact_prediction():
    class Dummy:
        def _begin(self,s,tau): self.first=s
        def _advance(self,s): self.actual=s
        def _place(self,s): return s
    stamp, future=SimpleNamespace(), SimpleNamespace()
    for kind in placement_classes(Dummy,Dummy):
        controller=kind()
        controller.projection=future
        controller._begin(stamp,None)
        controller._advance(stamp)
        assert controller.first is future and controller.actual is stamp
        assert controller._place(stamp) is future


@pytest.mark.parametrize('leg', range(4))
def test_brace_restores_only_low_corner_and_fades_before_contact(leg):
    mate = 3-leg
    side = 1 if mate % 2 else -1
    samples = SimpleNamespace(rpy=np.array([[side*.17, 0., 0.]]), omega=np.zeros((1, 3)),
                              pos=np.zeros((1, 3)), q=np.zeros((1, 12)))
    preload = np.array([[-.013, .067, -.1]]*4)
    finish = SimpleNamespace(leg=leg, swing_ticks=10, preload=preload, fault='')
    parent = np.arange(12, dtype=float)
    agent = ObservationLead('brace')
    previous = parent
    for t in range(11):
        finish.step = t
        agent.estimate(t, t, samples, 0)
        target = agent.restore(finish, parent)
        delta = (target-parent).reshape(4, 3)
        assert (delta[np.arange(4)!=mate] == 0.).all()
        assert abs(target-previous).max() <= .01000001
        fraction = delta[mate]/preload[mate]
        np.testing.assert_allclose(fraction, fraction[0], atol=1.e-12)
        assert 0. <= fraction[0] <= .55
        if 3 <= t <= 7:
            assert np.max(abs(delta)) == pytest.approx(.03)
        previous = target
    np.testing.assert_array_equal(target, parent)
    np.testing.assert_array_equal(parent, np.arange(12))
    log = agent.export()['brace_trace']
    assert log.shape == (11, 6)
    assert (log[:, 1]==leg).all() and (log[:, 4]==mate).all()
    assert log[0, 5] == log[-1, 5] == 0.
    assert max(log[:, 5]) == .03


@pytest.mark.parametrize('roll,rate', [(0., 0.), (-.1, -.5), (.105, -.8)])
def test_brace_ignores_other_side_and_currently_leveling(roll, rate):
    measured = SimpleNamespace(rpy=np.array([[roll, 0., 0.]]), omega=np.array([[rate, 0., 0.]]),
                               pos=np.zeros((1, 3)), q=np.zeros((1, 12)))
    finish = SimpleNamespace(leg=0, step=5, swing_ticks=12, preload=np.ones((4,3)), fault='')
    agent = ObservationLead('brace')
    agent.estimate(0, 0, measured, 0)
    base = np.zeros(12)
    assert agent.restore(finish, base) is base
    finish.leg = None
    agent.estimate(1, 1, measured, 0)
    assert agent.restore(finish, base) is base
    assert agent.export()['brace_trace'][-1].tolist() == [1, -1, roll, rate, -1, 0.]


def test_actor_only_skips_geometry_and_both_have_same_observer():
    assert not ObservationLead('actor').geometry
    assert not ObservationLead('landing').actor
    for mode in ('both', 'brace'):
        agent = ObservationLead(mode)
        assert agent.geometry and agent.actor
    with pytest.raises(ValueError):
        ObservationLead('unknown')
