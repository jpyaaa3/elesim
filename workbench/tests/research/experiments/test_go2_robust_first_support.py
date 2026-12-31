import numpy as np
from scipy.spatial.transform import Rotation

from workbench.research.experiments.go2_robust_first_support import jacobian, relieve
from workbench.research.experiments.go2_home_phase import feet_of


def test_jacobian_at_the_actual_offset_toe():
    q = np.repeat([.1, .7, -1.1], 4)
    for i in range(4):
        step = np.eye(12)[i::4]*1.e-6
        expected = np.column_stack([(feet_of(q+d)[i]-feet_of(q-d)[i])/2.e-6 for d in step])
        np.testing.assert_allclose(jacobian(q, i), expected, atol=1.e-9)


def test_only_supported_shear_changes_without_vertical_or_new_motor_saturation():
    q = np.repeat([.1, .7, -1.1], 4)
    rot = Rotation.from_euler('xyz', [.15, -.20, .9]).as_matrix()
    jt = (rot @ jacobian(q, 2)).T
    tau = np.zeros(12)
    tau[2::4] = jt @ [-25., -16., -21.]
    load = np.array([0., 85., 42., 0.])
    def run(previous):
        return relieve(q, q*0, tau, rot, load, previous)
    np.testing.assert_array_equal(run(load*0), tau)
    new = run(load)
    assert 0 < abs(new-tau).max() <= 1.500001
    assert not (new.reshape(3, 4)[:, [0,1,3]]).any()
    f = np.linalg.solve(jt, new[2::4])
    assert abs(f[2]+21.) < 1.e-10 and np.linalg.norm(f[:2]) < np.hypot(25., 16.)
    tau[2] = 24.
    np.testing.assert_array_equal(run(load), tau)
