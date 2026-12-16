from __future__ import annotations

import unittest
from unittest.mock import patch

from elesim_pilot.pick.actions import ControlService
from elesim_pilot.vision.pick.core import ObjectPickPhase
from elesim_pilot.pick.state import PanelState


class TestPickE2E(unittest.TestCase):
    def test_rejects_when_busy(self) -> None:
        svc = ControlService(PanelState())
        svc._pick_e2e_worker = type("T", (), {"is_alive": lambda self: True})()
        svc.start_look_aim_grasp_e2e()
        self.assertTrue(svc.state.pick_failed)
        self.assertEqual(svc.state.pick_status_msg, "busy")

    def test_chains_look_aim_grasp(self) -> None:
        svc = ControlService(PanelState(), client=object())
        calls: list[str] = []

        def _look() -> None:
            calls.append("look")
            svc.state.set_pick_status(
                running=False,
                failed=False,
                phase=ObjectPickPhase.DONE.value,
                msg="look done",
            )

        def _aim() -> None:
            calls.append("aim")
            svc.state.set_pick_status(
                running=False,
                failed=False,
                phase=ObjectPickPhase.DONE.value,
                msg="aim done",
            )

        def _grasp() -> None:
            calls.append("grasp")
            svc.state.set_pick_status(
                running=False,
                failed=False,
                phase=ObjectPickPhase.DONE.value,
                msg="grasp done | claw closed",
            )

        with patch.object(svc, "start_look", side_effect=_look), patch.object(
            svc,
            "start_aim",
            side_effect=_aim,
        ), patch.object(svc, "start_grasp", side_effect=_grasp), patch.object(
            svc,
            "start_ready_pose",
        ) as mock_ready, patch.object(
            svc,
            "start_pick_forward",
        ) as mock_pick:
            svc.start_look_aim_grasp_e2e()
            worker = svc._pick_e2e_worker
            if worker is not None:
                worker.join(timeout=2.0)
                self.assertFalse(worker.is_alive(), f"workflow still running after {calls}")

        self.assertEqual(calls, ["look", "aim", "grasp"])
        mock_ready.assert_not_called()
        mock_pick.assert_not_called()
        self.assertFalse(svc.state.pick_failed)
        self.assertEqual(svc.state.pick_phase, ObjectPickPhase.DONE.value)
        self.assertIn("E2E done", svc.state.pick_status_msg)


if __name__ == "__main__":
    unittest.main()
