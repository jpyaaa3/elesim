"""Compare the early range screen to the unchanged Go2 workspace implementation."""
import numpy as np
from scipy.spatial.transform import Rotation

from elesim_sim.robot.go2 import foot_workspace as native
from workbench.research.experiments.go2_robust_handover_geometry import GroundSearch


LOWER = np.array([-.95, -1.45, -2.68])
UPPER = np.array([.95, 2.57, -.87776])


def check(search, *args):
    expected, ok = native.project_ground_target(*args)
    actual, feasible = search.project(*args)
    np.testing.assert_array_equal(actual, expected)
    assert feasible == ok
    if feasible:
        assert native.reachable(args[0], actual, *args[2:])
    assert actual[2] == args[1][2]


def test_four_legs_full_search_and_unreachable_footprints():
    search = GroundSearch(native)
    rng = np.random.default_rng(2198)
    for leg in range(4):
        for _ in range(80):
            base = rng.uniform([-10., -10., .23], [10., 10., .46])
            rot = Rotation.from_euler('xyz', rng.uniform([-.17, -.17, -3.14],
                                                         [.17, .17, 3.14])).as_matrix()
            target = base+rot @ (search.offset[leg]+rng.uniform(-.38, .38, size=3))
            target[2] = .025
            check(search, leg, target, base, rot, LOWER, UPPER)
    assert 0 < search.scans < search.calls and search.skipped and search.checked


def test_limits_and_near_boundary_use_exact_ik():
    search = GroundSearch(native)
    base = np.array([.4, -.31, .3])
    rot = np.eye(3)
    for leg in range(4):
        for eps in (0., 1.e-12, -1.e-12, 1.e-7, -1.e-7):
            target = base+native.foot_position_body(leg, [.1, .9, UPPER[2]+eps])
            check(search, leg, target, base, rot, LOWER, UPPER)
            check(search, leg, target, base, rot, LOWER, np.array([.05, 1., UPPER[2]]))
            check(search, leg, target, base, rot, LOWER, np.array([.05, 1., 0.]))
