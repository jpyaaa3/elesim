from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np

from elesim_pilot.config import PerceptionConfig
from elesim_pilot.vision.perception.capture import PerceptionCapture, TrackerPhase


def _make_det(*, shift_x: int = 0) -> SimpleNamespace:
    mask = np.zeros((48, 64), dtype=np.uint8)
    mask[16:32, 24 + shift_x : 40 + shift_x] = 255
    return SimpleNamespace(
        mask=mask,
        bbox_xyxy=(24 + shift_x, 16, 40 + shift_x, 32),
        label="ball",
        confidence=0.95,
    )


class _FakeTracker:
    backend_name = "fake-csrt"

    def __init__(self, *, drift_px: int = 2) -> None:
        self.initialized = False
        self._bbox = (24, 16, 40, 32)
        self._drift = int(drift_px)
        self._fail_after: int | None = None
        self._updates = 0

    def init(self, _frame, bbox) -> bool:
        self._bbox = tuple(int(v) for v in bbox)
        self.initialized = True
        return True

    def update(self, _frame):
        self._updates += 1
        if self._fail_after is not None and self._updates > self._fail_after:
            return None
        x0, y0, x1, y1 = self._bbox
        x0 += self._drift
        x1 += self._drift
        self._bbox = (x0, y0, x1, y1)
        return self._bbox

    def reset(self) -> None:
        self.initialized = False
        self._updates = 0


class _Frame:
    color_bgr = np.zeros((48, 64, 3), dtype=np.uint8)
    depth_raw = np.ones((48, 64), dtype=np.uint16) * 500
    depth_scale = 0.001

    class _Intrinsics:
        fx = fy = 600.0
        cx = 32.0
        cy = 24.0
        width = 64
        height = 48

    intrinsics = _Intrinsics()


class TestYoloSegPipeline(unittest.TestCase):
    def _run_loop(
        self,
        *,
        det_schedule: list,
        published_masks=None,
        aux_tracker: _FakeTracker | None = None,
        track_aux_csrt: bool = True,
        track_lost_frames: int = 5,
        reacquire_on_lost: bool = True,
    ) -> PerceptionCapture:
        frame_count = 0

        class _Cam:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def capture(self):
                nonlocal frame_count
                frame_count += 1
                if frame_count >= len(det_schedule):
                    cap._stop_event.set()
                return _Frame()

        def _list_dets(_detector, _color):
            item = det_schedule[frame_count - 1]
            return [] if item is None else [item]

        def _pick(dets, _label):
            return dets[0] if dets else None

        def _measure(_det, **kwargs):
            return np.array([0.01, 0.0, 0.5], dtype=float)

        def _build_obs(**kwargs):
            return SimpleNamespace(
                label="ball",
                confidence=0.95,
                p_camera_object=np.array([0.01, 0.0, 0.5]),
            )

        config = PerceptionConfig(
            pipeline="yolo_seg",
            publish_hz=100.0,
            track_lost_frames=int(track_lost_frames),
            track_aux_csrt=bool(track_aux_csrt),
            track_coast_max_frames=12,
            reacquire_on_lost=bool(reacquire_on_lost),
        )
        cap = PerceptionCapture(config, publish_fn=lambda **kwargs: (0.0, 0.0, 0.5))
        if published_masks is not None:
            original = cap._publish_observation

            def capture_publish(*args, **kwargs):
                published_masks.append(kwargs["det"].mask.copy())
                return original(*args, **kwargs)

            cap._publish_observation = capture_publish
        cap._run_camera_yolo_seg(
            detector=MagicMock(),
            detector_cfg={"mask_erode_px": 0, "z_min_m": 0.1, "z_max_m": 2.0},
            measure_detection=_measure,
            build_camera_observation=_build_obs,
            list_frame_detections=_list_dets,
            pick_target_detection=_pick,
            model_class_names=lambda _d: [],
            RealSenseCamera=_Cam,
            show_preview=False,
            draw_detection_overlay=lambda *a, **k: None,
            show_preview_fn=lambda *a, **k: -1,
            target_label="ball",
            publish_period=0.0,
            normalized_detection_center_uv=lambda det, **k: (0.0, 0.0),
            detection_scale=lambda det, **k: 0.05,
            aux_tracker=aux_tracker,
        )

        return cap

    def test_normalize_pipeline(self) -> None:
        self.assertEqual(PerceptionCapture._normalize_pipeline("yolo_seg"), "yolo_seg")
        self.assertEqual(PerceptionCapture._normalize_pipeline("yolo-seg"), "yolo_seg")
        self.assertEqual(PerceptionCapture._normalize_pipeline("yolo_only"), "yolo_seg")
        self.assertEqual(PerceptionCapture._normalize_pipeline("search_track"), "search_track")

    def test_uses_yolo_mask_pipeline(self) -> None:
        self.assertTrue(PerceptionCapture._uses_yolo_mask_pipeline("yolo_seg"))
        self.assertFalse(PerceptionCapture._uses_yolo_mask_pipeline("search_track"))

    def test_yolo_seg_loop_increments_track_ok(self) -> None:
        det = _make_det()
        cap = self._run_loop(det_schedule=[det, det, det], track_aux_csrt=False)

        snap = cap.snapshot()
        self.assertEqual(str(snap.tracker_phase), TrackerPhase.TRACK.value)
        self.assertEqual(snap.track_ok_frames, 3)
        self.assertEqual(str(snap.tracker_backend), "yolo-seg")

    def test_yolo_seg_coast_maintains_track_ok_on_yolo_miss(self) -> None:
        det = _make_det()
        tracker = _FakeTracker(drift_px=2)
        cap = self._run_loop(
            det_schedule=[det, det, None, None, det],
            aux_tracker=tracker,
        )

        snap = cap.snapshot()
        self.assertEqual(str(snap.tracker_phase), TrackerPhase.TRACK.value)
        self.assertEqual(snap.track_ok_frames, 5)
        self.assertIn("csrt", str(snap.tracker_backend).lower())

    def test_yolo_seg_dual_miss_resets_track_ok(self) -> None:
        det = _make_det()
        tracker = _FakeTracker(drift_px=2)
        tracker._fail_after = 0
        cap = self._run_loop(
            det_schedule=[det, det, None, None],
            aux_tracker=tracker,
        )

        snap = cap.snapshot()
        self.assertEqual(int(snap.track_ok_frames), 0)

    def test_yolo_seg_target_lost_does_not_mark_camera_failed(self) -> None:
        det = _make_det()
        cap = self._run_loop(
            det_schedule=[det, None, None],
            track_aux_csrt=False,
            track_lost_frames=1,
            reacquire_on_lost=False,
        )

        snap = cap.snapshot()
        self.assertFalse(snap.failed)
        self.assertEqual(snap.tracker_phase, TrackerPhase.SEARCH.value)
        self.assertEqual(snap.track_ok_frames, 0)

    def test_coast_publish_mask_not_full_rectangle(self) -> None:
        det = _make_det()
        det.mask[20:28, 28:36] = 0  # A rectangle replacement would fill this hole.
        original = det.mask.copy()
        masks = []
        self._run_loop(det_schedule=[det, None, None], aux_tracker=_FakeTracker(drift_px=1),
                       published_masks=masks)
        self.assertEqual(len(masks), 3)
        for shift, mask in enumerate(masks):
            np.testing.assert_array_equal(mask, np.roll(original, shift, axis=1), err_msg=f"frame {shift}")


def test_yolo_single_target_only_expands_ranked_matching_masks(monkeypatch):
    from elesim_pilot.vision.perception import yolo_detector as yolo

    class Boxes:
        data = np.array([[0, 0, 3, 3, 93, .95, 0],
                         [0, 0, 3, 3, 22, .85, 1],
                         [0, 0, 3, 3, 17, .85, 1],
                         [0, 0, 3, 3, 42, .70, 1]])
        def __len__(self):
            return len(self.data)

    detector = yolo.YoloDetector.__new__(yolo.YoloDetector)
    detector._conf, detector._min_area, detector._mask_threshold = .2, 4, .5
    detector._target_label = 'target'
    detector._predict_raw = lambda _: [SimpleNamespace(boxes=Boxes(), names={0: 'Other', 1: 'Target'})]
    extracted = []
    def mask(result, index, height, width, **_kwargs):
        extracted.append(index)
        return np.full((height, width), index != 1, np.uint8)
    monkeypatch.setattr(yolo, '_extract_seg_mask', mask)
    image = np.zeros((4, 4, 3), np.uint8)
    assert detector.detect(image).confidence == .85
    assert extracted == [1, 2]
    assert [row.confidence for row in detector.list_detections(image)] == [.95, .85, .70]


if __name__ == "__main__":
    unittest.main()
