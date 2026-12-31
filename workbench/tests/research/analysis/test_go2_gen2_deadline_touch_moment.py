import numpy as np
import pytest

from workbench.research.analysis import go2_gen2_deadline_touch_moment as moment


def test_arrivals_never_bridge_a_loaded_sample_and_end_at_tick_24():
    loads = np.zeros((30,4))
    loads[2,0] = loads[4,0] = 6.
    loads[2,1] = 5.
    loads[3,1] = 10.
    loads[26:28,2] = 12.
    loads[27,3] = 13.
    assert list(moment.arrivals(loads,2)) == [(3,1),(26,2)]
    with pytest.raises(ValueError):
        list(moment.arrivals(loads[:26],2))


def test_sample_uses_the_previous_two_positions_and_the_force_ending_at_k():
    foot, com, force = np.zeros((4,4,3)),np.zeros((4,3)),np.zeros((3,4,3))
    foot[1,2,1], foot[2,2,1] = .01,.15
    com[2] = [0,.05,.3]
    force[1,2] = [0,-10,40]
    expected = [1.,100.,-10.,40.,3.,-4.,-1.]
    np.testing.assert_allclose(moment.sample(foot,com,force,2,2,np.pi/2),expected,atol=1.e-12)


def test_invalid_force_clock():
    z = dict(rows=np.zeros((30,59)),gen2_reaction=np.zeros((29,4,3)),
             robust_phase=np.array(["decel"]*29))
    z["rows"][5,10] = 100.
    with pytest.raises(ValueError,match="misaligned"):
        moment.episode(z,2)
