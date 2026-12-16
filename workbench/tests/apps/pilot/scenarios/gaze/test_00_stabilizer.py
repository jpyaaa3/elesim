from __future__ import annotations

import unittest

import numpy as np

from elesim_pilot.gaze.stabilizer import GazeStabilizer, GazeStabilizerConfig
from elesim_pilot.pick.control_ownership import ControlOwner, ControlOwnership, ControlState


class GazeStabilizerTests(unittest.TestCase):
    def test_positive_u_err_reduces_with_negative_du_s(self) -> None:
        cfg = GazeStabilizerConfig(enable_feedback=True, enable_base_ff=False, uv_gain=1.0)
        stab = GazeStabilizer(cfg)
        jacobian = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=float)
        du = stab.compute_display_u_delta(
            uv_error=np.array([0.1, 0.0], dtype=float),
            jacobian=jacobian,
        )
        self.assertLess(float(du[1]), 0.0)

    def test_base_ff_additive(self) -> None:
        cfg = GazeStabilizerConfig(
            enable_feedback=True,
            enable_base_ff=True,
            base_ff_gain_pitch=0.5,
        )
        stab = GazeStabilizer(cfg)
        du = stab.compute_display_u_delta(
            uv_error=np.array([0.1, 0.2]),
            jacobian=np.eye(2, 3),
            base_ang_vel_body=np.array([0.0, 1.0, 0.0], dtype=float),
        )
        feedback = stab.compute_display_u_delta(
            uv_error=np.array([0.1, 0.2]), jacobian=np.eye(2, 3)
        )
        self.assertLess(feedback[1], 0)
        np.testing.assert_allclose(du - feedback, [0., -0.5, 0.])


class ControlOwnershipExtendedTests(unittest.TestCase):
    def test_heartbeat_timeout_fails(self) -> None:
        now = [0.0]
        gate = ControlOwnership(heartbeat_timeout_s=0.01, clock=lambda: now[0])
        gate.acquire(ControlOwner.GAZE_TRACK, state=ControlState.GAZE_TRACK)
        gate.heartbeat(ControlOwner.GAZE_TRACK)
        now[0] = 0.05
        _ = gate.owner
        self.assertEqual(gate.current_state(), ControlState.FAILED)
        self.assertEqual(gate.owner, ControlOwner.NONE)

    def test_only_current_owner_can_release_walk(self) -> None:
        gate = ControlOwnership()
        gate.acquire(ControlOwner.WALK_APPROACH, state=ControlState.WALK_APPROACH)
        gate.release(ControlOwner.GAZE_TRACK)
        self.assertEqual(gate.owner, ControlOwner.WALK_APPROACH)
        gate.release(ControlOwner.WALK_APPROACH)
        self.assertEqual(gate.current_state(), ControlState.IDLE)


if __name__ == "__main__":
    unittest.main()
