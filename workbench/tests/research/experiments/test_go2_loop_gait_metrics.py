"""Analytic knee and sole heights on the physical Go2 collision model."""
from pathlib import Path

import numpy as np

from workbench.research.experiments.go2_loop_gait_metrics import FloorClearance, LEG_PARTS, cycle_yaw, yaw_gate


def test_knee_height_tracks_own_sole_during_stance_and_swing():
    root = Path(__file__).resolve().parents[4]
    urdf = root / 'payload/data/models/assemblies/zed-mini/robot.physics.urdf'
    names = [f'{leg}_{part}' for leg in ('FL', 'FR') for part in LEG_PARTS]
    floor = FloorClearance(urdf, names)
    pos = np.zeros((2, len(names), 3))
    pos[..., 2] = .35
    pos[:, names.index('FL_calf'), 2] = [.15, .21]
    pos[:, names.index('FR_calf'), 2] = [.19, .14]
    pos[:, names.index('FL_foot'), 2] = [.018, .08]
    pos[:, names.index('FR_foot'), 2] = [.05, .02]
    quat = np.zeros((2, len(names), 4))
    quat[..., 0] = 1.
    # Under a +90 degree pitch, the FL foot sphere's -2 mm x offset
    # projects upward. All other foot spheres keep a horizontal offset.
    quat[1, names.index('FL_foot')] = [2**-.5, 0., 2**-.5, 0.]

    gap, shaft, knee_sole, knee_floor = floor.measure(pos, quat, knee_metrics=True)
    np.testing.assert_array_equal((gap, shaft), floor.measure(pos, quat))
    np.testing.assert_allclose(knee_floor, [[.15, .19], [.21, .14]])
    np.testing.assert_allclose(knee_sole, [[.154, .162], [.15, .142]])
    np.testing.assert_allclose(knee_floor - knee_sole, [[-.004, .028], [.06, -.002]])


def test_yaw_checks_every_boundary_without_penalizing_half_stride_swing():
    # Cross ±180° repeatedly. Each half turns 8° but after a full stride
    # the orientation is identical to the initial one.
    angles = np.deg2rad([179., 187., 179., 187., 179.])
    states = np.zeros((len(angles), 1, 13))
    states[:, 0, 3] = np.cos(angles/2)
    states[:, 0, 6] = np.sin(angles/2)
    halves, net, _, _ = cycle_yaw(states, np.deg2rad([179.]), period=2)
    np.testing.assert_allclose(halves[:, 0], [8., -8., 8., -8.])
    step, drift, passes = yaw_gate(net, [2])
    np.testing.assert_allclose([step, drift], 0., atol=1e-10)
    assert passes.tolist() == [True]


def test_yaw_rejects_one_bad_stride_or_accumulation_even_when_final_yaw_is_zero():
    net = np.zeros((10, 5))
    net[:2, 0] = [.26, -.26]
    net[:5, 1], net[5:, 1] = .25, -.25
    net[:4, 2], net[4:8, 2] = .25, -.25
    net[4:, 3] = np.nan  # No observations after falling.
    net[2, 4] = np.nan  # Missing measurement while still walking.
    step, drift, passes = yaw_gate(net, [10, 10, 10, 4, 10])
    np.testing.assert_allclose(step[:4], [.26, .25, .25, 0.])
    np.testing.assert_allclose(drift[:4], [.26, 1.25, 1., 0.])
    assert passes.tolist() == [False, False, True, False, False]
