from __future__ import annotations

from types import SimpleNamespace

import pytest

from elesim_pilot.config import PerceptionConfig
from elesim_pilot.pick import ControlService, PanelState


@pytest.mark.parametrize("patch", [{"provider": "host"}, {"run_local": False}])
def test_unsupported_remote_update_preserves_current_config(patch) -> None:
    baseline = PerceptionConfig(target_label="keep")
    state = PanelState()
    service = ControlService(state, perception_cfg=baseline)
    previous_label = state.visual_target_label
    with pytest.raises(ValueError, match="Pilot-owned local perception"):
        service.update_perception_config({"target_label": "discard", **patch})
    assert service._perception_cfg is baseline
    assert state.visual_target_label == previous_label


def test_ui_perception_patch_preserves_controller_only_tracking_fields() -> None:
    baseline = PerceptionConfig(
        target_label="old",
        track_lost_frames=37,
        track_csrt_psr_threshold=0.123,
    )
    service = ControlService(PanelState(), perception_cfg=baseline)
    ui_patch = SimpleNamespace(
        enabled=True,
        detector_config="detector.json",
        mode="sim",
        detector="hsv",
        provider="local",
        target_label="sim_sphere",
        yolo_device="",
        publish_hz=12.0,
        show_preview=False,
        pipeline="yolo_seg",
        tracker="csrt",
        run_local=True,
    )

    service.update_perception_config(ui_patch)

    assert isinstance(service._perception_cfg, PerceptionConfig)
    assert service._perception_cfg.target_label == "sim_sphere"
    assert service._perception_cfg.track_lost_frames == 37
    assert service._perception_cfg.track_csrt_psr_threshold == 0.123


def test_yolo_single_target_only_expands_ranked_matching_masks(monkeypatch):
    from types import SimpleNamespace
    import numpy as np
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
