import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from workbench.research.analysis.go2_robust_foot_roll import analyze, rolling, reconstruct


@pytest.mark.parametrize("axis,expected", [("y",[11.,0.]),("x",[0.,-11.]),("z",[0.,0.])])
def test_world_angular_change_with_rotated_initial_pose(axis, expected):
    orientation = Rotation.from_euler(axis, [0., .25, .5])*Rotation.from_euler("xyz", [.4,-.3,.7])
    np.testing.assert_allclose(rolling(orientation)[-1], expected, atol=1.e-12)


def test_do_not_discount_rolling_or_bridge_unloaded_gap():
    r = np.zeros((4, 59))
    r[:, 10] = [15., 15., 3., 20.]
    r[:, 44] = [0., .011, .02, .03]
    roll = rolling(Rotation.from_euler("y", [0., .5, .5, .5]))
    terrain = analyze(r, 0, roll)
    assert terrain["first"] == 1 and terrain["centre_mm"] == 11.
    assert terrain["peak_residual_mm"] < 1.e-10
    forward = analyze(r, 0, roll, straight=True)
    assert forward["centre_mm"] == 30. and forward["residual_mm"] == pytest.approx(19.)


def test_missing_orientation_or_wrong_toe_offset_cannot_pass():
    z = dict(rows=np.zeros((221,59)), links=["FL_foot"], pos=np.zeros((56,1,3)),
             quat=np.tile([1.,0.,0.,0.], (56,1,1)))
    with pytest.raises(AssertionError):
        next(reconstruct(z,0))
    z["quat"][12,0] = [0.,1.,0.,0.]
    with pytest.raises(ValueError, match="orientation"):
        next(reconstruct(z,0))


def test_random_clock_requires_all_three_seconds():
    z = dict(rows=np.zeros((301, 59)), links=[k+"_foot" for k in ("FL", "FR", "RL", "RR")],
             pos=np.tile([.002, 0., 0.], (76, 4, 1)),
             quat=np.tile([1., 0., 0., 0.], (76, 4, 1)), fault="")
    z["rows"][:, 10:14] = 10
    z["rows"][299, 44] = .025
    fl, *_ = reconstruct(z, 0, tail=300)
    assert fl["peak"] == 299 and fl["centre_mm"] == 25
    with pytest.raises(ValueError, match="incomplete trajectory"):
        list(reconstruct(z, 0))
    z["rows"] = z["rows"][:221]
    with pytest.raises(ValueError, match="incomplete trajectory"):
        list(reconstruct(z, 0, tail=300))
