from __future__ import annotations

import unittest
from unittest.mock import patch

import numpy as np

from elesim_pilot.pick.actions import ControlService
from elesim_pilot.pick.state import PanelState


class TestAimDriftDirection(unittest.TestCase):
    def test_same_object_gives_zero_drift_with_pick_standoff(self) -> None:
        svc = ControlService(PanelState())
        svc.state.visual_look_distance_m = 0.30
        svc.state.visual_ready_distance_m = 0.20
        obj = (0.5, 0.0, 0.2)
        with patch.object(svc, "_pick_ready_direction", return_value=(1.0, 0.0, 0.0)):
            pack = svc._pick_ready_pose_drift_vectors(initial_object=obj, centered_object=obj)

        self.assertIsNotNone(pack)
        initial, centered, drift = pack
        for stage, ready in (("initial", initial), ("centered", centered)):
            with self.subTest(stage=stage):
                np.testing.assert_allclose(ready, (0.30, 0.0, 0.2), atol=1e-6)
        np.testing.assert_allclose(drift, 0.0, atol=1e-6)

    def test_object_shift_yields_nonzero_drift(self) -> None:
        svc = ControlService(PanelState())
        direction = (0.0, 1.0, 0.0)
        initial = (0.5, 0.0, 0.2)
        centered = (0.5, 0.01, 0.2)

        with patch.object(svc, "_pick_ready_direction", return_value=direction):
            pack = svc._pick_ready_pose_drift_vectors(
                initial_object=initial,
                centered_object=centered,
            )

        self.assertIsNotNone(pack)
        _, _, drift = pack
        self.assertAlmostEqual(float(drift[1]), -0.01, places=6)

    def test_pick_target_stays_at_centered_object_not_initial(self) -> None:
        svc = ControlService(PanelState())
        direction = (1.0, 0.0, 0.0)
        initial = (0.322, 0.026, 0.883)
        centered = (0.336, 0.030, 0.912)

        with patch.object(svc, "_pick_ready_direction", return_value=direction):
            pack = svc._pick_ready_pose_drift_vectors(
                initial_object=initial,
                centered_object=centered,
            )
        self.assertIsNotNone(pack)
        _, centered_ready, drift = pack

        svc._pick_centered_object_world_xyz = centered
        svc._pick_centered_ready_pose_world_xyz = centered_ready
        svc._pick_corrected_object_world_xyz = centered

        ready = svc._pick_corrected_ready_pose()
        self.assertIsNotNone(ready)
        assert ready is not None
        np.testing.assert_allclose(ready, centered_ready, atol=1e-6)
        np.testing.assert_allclose(svc._pick_corrected_object_world_xyz, centered, atol=1e-6)
        legacy_undo = np.asarray(centered, dtype=float) + drift
        np.testing.assert_allclose(legacy_undo, initial, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
