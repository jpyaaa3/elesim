from types import SimpleNamespace
import sys

import numpy as np
from scipy.spatial.transform import Rotation

from workbench.research.analysis import go2_gen2_support_edges
from workbench.research.support import go2_gen2_deadline_edge_brake as brake
from workbench.research.experiments import go2_repair_finish


def sample():
    return SimpleNamespace(rpy=np.zeros((1,3)),omega=np.zeros((1,3)),
        world_velocity=np.zeros((1,3)),loads=np.array([[60.,60.,40.,40.]]),
        rot=Rotation.identity(1),q=np.tile([0.,.7,-1.5],4)[None],
        pos=np.array([[1.,0.,.33]]),feet=np.array([[[1.20,.12,.02],[1.08,-.12,.02],
                                                    [.74,.14,.02],[.82,-.14,.02]]]))


def test_no_moment_about_estimate_and_load_limits():
    s=sample()
    offset=np.array([.04,.015])
    s.world_velocity[0,0]=.8
    forces=brake.contact(s,offset,.05)
    assert forces[:,0].sum()>0. and not forces[2:].any()
    assert np.allclose(np.cross(s.feet[0]-s.pos[0]-np.r_[offset,0.],forces).sum(0),0.)
    assert (abs(forces[:,2])<=.12*(s.loads[0]-5.)+1.e-10).all()
    assert (np.linalg.norm(forces[:,:2],axis=1)<=.08*(s.loads[0]-5.)+1.e-10).all()
    s.loads[0,1]=5.
    assert not brake.contact(s,offset,.05).any()


def test_gate_and_handoff(monkeypatch):
    monkeypatch.setitem(sys.modules,"go2_repair_finish",go2_repair_finish)
    monkeypatch.setitem(sys.modules,"go2_gen2_support_edges",go2_gen2_support_edges)
    s=sample()
    b=brake.EdgeBrake()
    goal=np.zeros(12)
    def tick(k, age):
        return b.target(k,age,[.8,0.,-.8],np.zeros(3),s,goal)
    assert tick(0,-1) is goal
    s.world_velocity[0,0]=1.2
    assert tick(1,0) is goal
    assert 0.<abs(tick(2,1)).max()<=.040001
    s.loads[0,0]=0.
    assert tick(3,2) is goal
    s.loads[0,0]=60.
    assert tick(4,3) is goal
    assert tick(5,4).any()
    assert tick(6,23) is goal and tick(7,24) is goal
    assert tick(8,0) is goal and not goal.any()
