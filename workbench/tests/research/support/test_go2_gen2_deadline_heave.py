from types import SimpleNamespace
import sys

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from workbench.research.support import go2_gen2_deadline_heave as h
from workbench.research.experiments import go2_repair_finish


def sample():
    return SimpleNamespace(rpy=np.array([[.02,.12,0.]]),omega=np.array([[0.,.15,0.]]),
        world_velocity=np.array([[.8,0.,.14]]),loads=np.array([[155.,0.,7.,12.]]),
        rot=Rotation.identity(1),q=np.tile([.1,.7,-1.5],4)[None],
        pos=np.array([[1.,0.,.33]]),feet=np.array([[[1.20,.12,.02],[1.06,-.12,.04],
                                                    [.74,.14,.02],[.82,-.14,.02]]]))


def test_support_ray_reduces_vertical_work_without_base_torque():
    s = sample()
    f,state = h.forces(s)
    assert 0 < f[:,2].sum() <= state[-1]+1.e-9
    assert np.all(f[:,2] <= .1*np.maximum(0.,s.loads[0]-5.)+1.e-9)
    assert np.allclose(np.cross(s.feet[0]-s.pos[0], f),0.,atol=1.e-12)
    assert (f[1]==0).all()


@pytest.mark.parametrize("case",["sinking","hind_loaded","airborne","nose_up"])
def test_inactive(case):
    s = sample()
    if case=="sinking":s.world_velocity[0,2] = -.001
    if case=="hind_loaded":s.loads.fill(50.)
    if case=="airborne":s.loads.fill(0.)
    if case=="nose_up":s.omega[0,1] = -2.
    assert not h.forces(s)[0].any()


def test_zero_at_servo_and_no_actor_mutation(monkeypatch):
    monkeypatch.setitem(sys.modules,"go2_repair_finish",go2_repair_finish)
    s = sample()
    brake = h.Heave()
    goal = np.zeros(12)
    actions = np.array([brake.target(k,k,[.8,0.,.8],np.zeros(3),s,goal) for k in range(26)])
    assert 0 < abs(actions).max() <= .04000001
    assert not actions[23:].any() and not goal.any()
    assert np.shape(brake.rows)==(24,19)


def test_impact_probe_reuses_exact_carrier_and_only_impact(monkeypatch):
    from workbench.research.support import go2_gen2_deadline_panels as panels
    assert panels.PANEL_SETS["heave-impact"] == panels.PANEL_SETS["impact"]
    original = panels.inputs

    def inputs(base, study):
        return {study:[dict(scene=study)]}

    monkeypatch.setattr(panels, "inputs", inputs)
    assert original(None, "heave-impact") == inputs(None, "impact")
    current, donors = panels.carrier(None, "heave-impact")
    reference, m2 = panels.carrier(None, "heave")
    assert current is reference and donors == {"impact"} and m2 == {"m2"}
