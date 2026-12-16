from __future__ import annotations

import unittest

import numpy as np

from elesim_pilot.vision.visual_servoing.local_image_jacobian import (
    compute_dq_lji,
    default_j_lji_seed,
)


class TestLjiSignFlipRegression(unittest.TestCase):
    def test_stacked_solver_reduces_v_and_z_with_same_sign_z_seg_coupling(self) -> None:
        j = default_j_lji_seed(
            center_u_gain=0.1,
            center_v_gain=0.1,
            command_direction=(-1, -1, 1, -1),
        )
        j[2, :] = [-0.3, 0.0, -0.18, -0.18]
        s = np.array([0.0, -0.5, 0.25], dtype=float)

        dq, _ = compute_dq_lji(
            j_lji=j,
            s_lji=s,
            damping=0.05,
            gain_u=0.35,
            gain_v=0.55,
            gain_z=0.45,
            max_dq_linear=0.01,
            max_dq_angle=0.012,
        )
        ds = j @ dq

        for i, feature in ((1, "v"), (2, "z")):
            with self.subTest(feature=feature):
                self.assertLess(abs(s[i] + ds[i]), abs(s[i]), f"{feature} error after LJI step")
        self.assertLessEqual(abs(float(dq[0])), 0.01)
        self.assertLessEqual(float(np.max(np.abs(dq[1:]))), 0.012)


if __name__ == "__main__":
    unittest.main()
