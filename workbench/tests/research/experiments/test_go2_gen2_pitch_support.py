"""Support and mirror constraints for a pitch correction during loaded CTS."""
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from elesim_sim.robot.go2.home_gait.equations import LEG_ORDER, JOINT_ORDER, mirror
from workbench.research.experiments.go2_gen2_pitch_support import pitch_target, pressure_pair
from workbench.research.experiments.go2_gen2_capture_reach import CaptureReach


def airborne(reflected=False, pitch=6.):
    s = sample([135., 0., 0., 70.], pitch, reflected=reflected)
    s.pos = np.array([[0., 0., .32]])
    s.world_velocity = Rotation.from_euler("z", s.rpy[:, 2]).apply([.8, 0., 0.])
    s.feet[0, s.loads[0] == 0., 2] += .03
    return s


@pytest.mark.parametrize("hind", [True, False])
def test_capture_mirror_and_landing_latch(hind):
    a, b = (CaptureReach(lower_hind=hind) for _ in range(2))
    left, right = airborne(), airborne(True)
    for k in range(25):
        if k == 7:
            left.loads[0, 1] = right.loads[0, 0] = 6.
        if k == 8:
            left.loads[0, 1] = right.loads[0, 0] = 0.
        x = a.step(k, left, [.8, 0., -.8])[LEG_ORDER]
        y = b.step(k, right, [.8, 0., .8])[LEG_ORDER]
        np.testing.assert_allclose(mirror(x), y, atol=1.e-12)
        assert abs(x).max() <= .05
        assert not x[:3].any() and not x[9:].any()
        assert x[3:6].any() == (0 < k < 7)
        assert x[6:9].any() == (hind and 4 <= k < 24)


@pytest.mark.parametrize("vx,pitch", [(-.8, 7.), (.8, 2.)])
def test_capture_exclusions_and_clock(vx, pitch):
    c = CaptureReach(lower_hind=True)
    for k in range(10):
        assert not c.step(k, airborne(pitch=pitch), [vx, 0., .8]).any()
    with pytest.raises(ValueError):
        c.step(11, airborne(), [vx, 0., .8])


def sample(loads, pitch=7., *, reflected=False):
    angles = np.deg2rad([3., pitch, -35.])
    gyro = np.array([.1, .2, -.72])
    feet = np.array([[.195, .13, .02], [.176, -.145, .02],
                     [-.302, .135, .02], [-.23, -.124, .02]])
    q = np.array([.03, -.02, -.03, .02, .6, 1., .65, .72, -1.4, -1.5, -1.33, -1.21])
    if reflected:
        angles *= [-1., 1., -1.]
        gyro *= [-1., 1., -1.]
        feet = feet[[1, 0, 3, 2]] * [1., -1., 1.]
        loads = np.asarray(loads)[[1, 0, 3, 2]]
        q = mirror(q[LEG_ORDER])[JOINT_ORDER]
    feet = Rotation.from_euler("z", angles[2]).apply(feet)
    return SimpleNamespace(feet=feet[None], loads=np.asarray(loads)[None], q=q[None],
                           rot=Rotation.from_euler("xyz", angles[None]).inv(),
                           rpy=angles[None], omega=gyro[None])


@pytest.mark.parametrize("loads", ([157, 0, 0, 49], [93, 72, 25, 4], [0, 140, 67, 0],
                                   [40, 40, 40, 40], [145, 19.9, 16.6, 48]))
def test_normal_pair_is_balanced_and_mirrors(loads):
    s = sample(loads)
    f = pressure_pair(s.rpy[0], s.omega[0], s.feet[0], s.loads[0])
    assert f[:2].sum() < 0. < f[2:].sum()
    assert abs(f.sum()) < 1.e-12
    assert np.all(abs(f) <= .15*np.maximum(0., s.loads[0]-5.) + 1.e-12)
    assert np.linalg.norm(f @ s.feet[0, :, :2]) <= 3.00000001
    actual = pitch_target(s, [.8, 0., -.8])
    twin = pitch_target(sample(loads, reflected=True), [.8, 0., .8])
    assert 0. < np.max(abs(actual)) <= .050000001
    assert not actual[LEG_ORDER].reshape(4, 3)[s.loads[0] <= 5.].any()
    np.testing.assert_allclose(twin[LEG_ORDER], mirror(actual[LEG_ORDER]), atol=1.e-12)


@pytest.mark.parametrize("loads,pitch,x", [([0, 0, 60, 70], 10., .8), ([55, 10, 0, 5], 9., .8),
                                            ([120, 0, 0, 30], 2., .8), ([75]*4, 7., 0.),
                                            ([75]*4, 7., -.8)])
def test_no_force_without_support_or_forward_request(loads, pitch, x):
    assert not pitch_target(sample(loads, pitch), [x, 0., -.8]).any()


@pytest.mark.parametrize("key", ["rpy", "feet", "loads", "omega", "q"])
def test_nonfinite_inputs_are_rejected(key):
    s = sample([75.]*4)
    getattr(s, key).flat[0] = np.nan
    with pytest.raises(ValueError):
        pitch_target(s, [.8, 0., .8])
