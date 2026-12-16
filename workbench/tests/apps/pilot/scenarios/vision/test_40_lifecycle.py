from __future__ import annotations

import unittest
from dataclasses import replace
from unittest.mock import MagicMock, patch

from elesim_pilot.config import PerceptionConfig
from elesim_pilot.pick.actions import ControlService
from elesim_pilot.vision.perception.capture import PerceptionCapture, PerceptionSnapshot
from elesim_pilot.pick.state import PanelState


class TestPerceptionStartStop(unittest.TestCase):
    def _service(self) -> ControlService:
        return ControlService(PanelState(), client=MagicMock())

    def test_stop_does_not_clear_newer_capture(self) -> None:
        svc = self._service()
        old, new = MagicMock(spec=PerceptionCapture), MagicMock(spec=PerceptionCapture)
        svc._perception_capture = old

        def replace_during_stop(**kwargs):
            svc._perception_capture = new
            svc._perception_capture_epoch = 2
            return True

        old.stop.side_effect = replace_during_stop
        svc.stop_perception_capture()
        old.stop.assert_called_once()
        new.stop.assert_not_called()
        self.assertIs(svc._perception_capture, new)
        self.assertEqual(int(svc._perception_capture_epoch), 2)

    def test_stale_snapshot_callback_ignored(self) -> None:
        svc = self._service()
        svc._perception_capture_epoch = 3
        live = PerceptionSnapshot(
            running=True,
            failed=False,
            status_msg="live",
            frame_idx=1,
            label="obj",
            confidence=0.9,
            p_camera=(0.0, 0.0, 0.5),
            p_world=(0.1, 0.0, 1.0),
            last_update_s=0.0,
        )
        svc._on_perception_snapshot(live, capture_epoch=3)
        svc._on_perception_snapshot(replace(live, running=False, status_msg="stopped"), capture_epoch=2)
        self.assertTrue(bool(svc.state.perception_running))
        self.assertEqual(str(svc.state.perception_status_msg), "live")

    @patch("elesim_pilot.pick.perception.PerceptionCapture", autospec=True)
    def test_start_replaces_stuck_running_capture(self, cap_cls: MagicMock) -> None:
        svc = self._service()
        stuck = MagicMock(spec=PerceptionCapture)
        stuck.is_running.return_value = True
        stuck.stop.return_value = False
        svc._perception_capture = stuck

        created = MagicMock()
        cap_cls.return_value = created

        svc.start_perception_capture(config=PerceptionConfig(mode="mock"))

        stuck.stop.assert_called_once()
        self.assertIs(svc._perception_capture, created)
        created.start.assert_called_once()

    def test_live_capture_waits_through_transient_frame_miss(self) -> None:
        cap = PerceptionCapture(
            PerceptionConfig(mode="sim"),
            publish_fn=lambda **kwargs: (0.0, 0.0, 0.5),
        )
        calls = 0

        class _Cam:
            def capture(self, *args, **kwargs):
                nonlocal calls
                calls += 1
                if calls == 1:
                    raise RuntimeError("no sim camera frame received")
                return "frame"

        frame = cap._capture_live_frame(_Cam())

        self.assertEqual(frame, "frame")
        self.assertFalse(bool(cap.snapshot().failed))
        self.assertIn("waiting for camera frame", str(cap.snapshot().status_msg))


if __name__ == "__main__":
    unittest.main()
