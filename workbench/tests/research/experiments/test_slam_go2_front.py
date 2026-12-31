"""Front texture must use the recorded mount and the matching tracked base."""
import json

import cv2
import numpy as np
import pytest

from workbench.research.experiments.slam.vent_live_pair import _front_photo


def test_front_pose_mask_and_session(tmp_path):
    def save(name, data):
        (tmp_path/name).write_text(json.dumps(data))

    (tmp_path/"map").mkdir()
    (tmp_path/"views").mkdir()
    np.savez(tmp_path/"map/estimate.npz", seq=[42], bodies=np.eye(4)[None])
    save("summary.json", dict(fixed=True, vent=True, fixture=dict(
        front_fov_y_deg=75., observer=[.34, 0., .33], look_at=[1.34, 0., .33])))
    meta = dict(source="sim", boot="a")
    name = "views/observer-0001.jpg"
    assert cv2.imwrite(str(tmp_path/name), np.full((360, 640, 3), 128, np.uint8))
    save("media.json", dict(**meta, sizes=dict(observer=[640, 360]),
                            captures=dict(observer=[dict(t=3., file=name)])))
    save("publications.json", [dict(seq=42, t=3.02, ok=True)])
    photo = _front_photo(tmp_path, meta, tmp_path)
    _, K, camera, valid = photo.view(np.array([42]), np.eye(4)[None])
    np.testing.assert_allclose(camera @ [0, 0, 1, 1], [1.34, 0., .01, 1])
    assert not valid[40, 320] and valid[180, 200]
    assert K[0, 2] == 319.5
    with pytest.raises(ValueError, match="tracked"):
        photo.view(np.array([43]), np.eye(4)[None])
    with pytest.raises(ValueError, match="session"):
        _front_photo(tmp_path, dict(meta, boot="b"), tmp_path)
    save("publications.json", [dict(seq=42, t=4., ok=True)])
    with pytest.raises(ValueError, match="nearby"):
        _front_photo(tmp_path, meta, tmp_path)
