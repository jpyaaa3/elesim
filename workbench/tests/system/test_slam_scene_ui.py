"""Evidence checks for the loopback UI scene exercise."""
from hashlib import sha256
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from workbench.tests.system import smoke_slam_scene_ui as probe


@pytest.mark.parametrize("reject", [False, True])
@pytest.mark.parametrize("corrupt", [False, True])
def test_plan_preserves_positive_load_and_retry(reject, corrupt):
    args = SimpleNamespace(manifest="good/scene.json", reject_observer=reject,
                           bad_atlas_manifest="damaged/scene.json" if corrupt else None)
    stages = probe._stages(args)
    assert [name for name, _, error in stages if not error] == ["pause", "loaded", "cleared"]
    assert stages[-2][2] == ("rebuilt observer request rejected" if reject else probe._FAULT)
    for label, command, error in stages:
        if command == "load_scene":
            assert (probe._manifest(args, label) == args.manifest) == (label != "bad_atlas")
            assert (probe._digest("a"*64, label) == "a"*64) == (label != "wrong_digest")
    assert sum(s[0] == "bad_atlas" for s in stages) == int(corrupt)


def test_saved_pair_matches_checked_pixels(tmp_path):
    images = {s: np.full((8, 7, 3), i*80, np.uint8) for i, s in enumerate(probe.STREAMS)}
    hub = SimpleNamespace(latest=lambda s: SimpleNamespace(color_bgr=images[s]))
    row = dict(frames={s: dict(sha256=sha256(i.tobytes()).hexdigest()) for s, i in images.items()})
    scene = SimpleNamespace(frame_hub=hub)
    probe._save_pair(tmp_path, "loaded", scene, row)
    for stream, image in images.items():
        saved = cv2.imread(str(tmp_path / row["frames"][stream]["file"]))
        np.testing.assert_array_equal(saved, image)
    images[probe.STREAMS[0]][0, 0, 0] ^= 1
    with pytest.raises(AssertionError, match="snapshot changed"):
        probe._save_pair(tmp_path, "changed", scene, row)
