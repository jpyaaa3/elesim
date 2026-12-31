
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from workbench.research.analysis import go2_gen2_deadline_floor_clock as floor
from elesim_sim.robot.go2.home_gait.equations import leg_angles


@pytest.mark.parametrize("xyz", [[0.,0.,0.],[.11,-.16,1.2],[-.12,.17,-2.5]])
def test_world_rotation(xyz):
    assert np.allclose(floor.rotation(xyz), Rotation.from_euler("xyz",xyz).as_matrix(), atol=1.e-12, rtol=0.)


@pytest.mark.parametrize("shift", [0., .01, -.05])
def test_stance_inverse(shift):
    feet = np.array([[.22,.12,-.29],[.23,-.15,-.28],[-.18,.1,-.31],[-.15,-.1,-.3]])+shift
    actual = np.stack([floor.angles(x,k) for k,x in enumerate(feet)])
    assert np.allclose(actual,leg_angles(feet),rtol=0.,atol=1.e-12)


def test_footprint_capped_in_world_coordinates():
    ref = {"body":[0.,0.,.3],"rpy":[0.,0.,0.],"feet":np.zeros((4,3))}
    a = dict(rows=np.zeros((1,59)),robust_feedback=np.zeros((1,52)))
    a["rows"][0,1:4] = [1.,0.,.29]
    obs = a["robust_feedback"][0]
    obs[5] = np.pi/2
    obs[6:8] = [.1,1.]
    obs[46:49] = [1.2,-.1,.01]
    target, stance = floor.geometry(ref,a,0,2)
    assert np.allclose(target,[1.008,.055,.3])
    assert np.allclose(stance,[-.155,-.192,0.])
