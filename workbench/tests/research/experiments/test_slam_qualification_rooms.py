"""Development-only checks. Never instantiate a reserved qualification layout."""
from pathlib import Path

import numpy as np
import pytest

from elesim_pilot.slam.geometry import Wrist
from workbench.research.experiments.slam import qualification_rooms as rooms
from workbench.research.experiments.slam.perturb_rooms import FPS, K, SHAPE


@pytest.mark.parametrize("case", [f"S{i:02d}" for i in range(1, 11)])
def test_practice_motion_and_arm_envelope(case):
    room, samples = rooms.fixture("practice", case, 17)
    n = {"S07": 49, "S08": 65, "S09": 41}.get(case, 33)
    assert len(samples) == n
    assert len(room.tiles) == 6 * len(room.boxes)
    assert np.all(room.boxes[:, 0] < room.boxes[:, 1])
    body, q = map(np.stack, zip(*samples))
    np.testing.assert_array_equal(body[0], np.eye(4))
    assert np.all(body[:, 2, 3] == 0.)
    np.testing.assert_allclose(np.linalg.det(body[:, :3, :3]), 1., atol=1e-12)
    assert q.shape == (n, 4) and np.all(np.isfinite(q))
    assert np.all((-.13 < q[:, 0]) & (q[:, 0] < 0.))
    assert np.all(np.abs(q[:, 1:]) < np.deg2rad([90., 36., 36.]))
    assert np.all(np.abs(np.diff(q, axis=0))*FPS < [.12, .4, .1, .1])
    if case in ("S01", "S02", "S03"):
        assert np.all(body == body[0])
    if case in ("S01", "S04", "S05", "S08"):
        assert np.all(q == q[0])
    if case == "S02":
        assert np.ptp(q[:, 1]) > .1 and np.all(q[:, [0, 2, 3]] == q[0, [0, 2, 3]])
        np.testing.assert_allclose(q[0], q[-1])
    if case == "S03":
        assert np.all(np.ptp(q, axis=0) > 0.)
        np.testing.assert_allclose(q, q[::-1])
    if case == "S04":
        assert np.all(np.diff(body[:, 0, 3]) > 0.)
        assert np.all(body[:, 1, 3] == 0.) and np.all(body[:, :3, :3] == np.eye(3))
    if case == "S05":
        assert np.all(body[:, :3, 3] == 0.) and np.min(body[:, 2, 2]) < .999
        assert abs(body[-1, 0, 1]) > .5
    if case in ("S06", "S07", "S09"):
        assert np.all(np.ptp(q, axis=0) > 0.)
        assert np.all(np.linalg.norm(np.diff(body[:, :3, 3], axis=0), axis=1) > 0.)
    if case == "S07":
        np.testing.assert_allclose(body[0], body[-1], atol=1e-12)
        np.testing.assert_allclose(q[0], q[-1], atol=1e-12)
        assert np.linalg.matrix_rank(body[:, :2, 3]) == 2
    if case == "S08":
        np.testing.assert_allclose(body[:11, :3, 3], body[:53:-1, :3, 3])
        np.testing.assert_allclose(body[:11, :3, 0], -body[:53:-1, :3, 0], atol=1e-12)
        assert np.all(body[10:55, :3, 3] == body[10, :3, 3])
        assert np.all(np.diff(body[:11, 0, 3]) > 0.)


def test_practice_s10_treads_shelf_and_marker_visible_from_real_lens():
    data = Path(__file__).resolve().parents[4] / "payload/data"
    wrist = Wrist(data / "models/arm/default.json",
                  data / "calibration/cameras/zed_mini.hand_eye.json", rooms.PLATE)
    room, samples = rooms.fixture("practice", "S10", 19)
    body, q = samples[0]
    camera = body @ wrist(q)
    targets = room.boxes[-3:].mean(axis=1)
    targets[:, 2] = [-.18, -.04, .72]  # Both top faces and shelf underside.
    targets = np.vstack([targets, [room.boxes[0, 1, 0], .05, .25]])
    local = (targets - camera[:3, 3]) @ camera[:3, :3]
    screen = local @ K.T
    assert np.all(screen > 0) and np.all(screen[:, :2] < screen[:, 2:] * SHAPE[::-1])
    xyz, _, faces = room.rays(camera, local)
    np.testing.assert_allclose(xyz, targets, atol=1e-12)
    np.testing.assert_array_equal(faces // 6, [6, 7, 8, 0])
    image, depth = room.camera(camera, K, SHAPE)
    assert np.isfinite(depth).all() and np.min(depth) > 0
    x, y = np.rint(screen[-1, :2] / screen[-1, 2]).astype(int)
    np.testing.assert_array_equal(image[y, x], [28, 42, 247])


def test_practice_validation_blocks_bad_inputs_and_intrusions(monkeypatch):
    for args in (("other", "S01", 7), ("practice", "S11", 7), ("practice", "S01", -1)):
        with pytest.raises(ValueError):
            rooms.fixture(*args)
    boxes = rooms._layout("practice")
    boxes[2] = [(1.61, -.2, -.32), (1.82, .2, .37)]
    monkeypatch.setattr(rooms, "_layout", lambda layout: boxes)
    with pytest.raises(ValueError, match="workspace"):
        rooms.fixture("practice", "S04", 7)
