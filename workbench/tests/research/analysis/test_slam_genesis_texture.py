"""Common held-out pixel support for fixed-body Genesis scans."""
import json
from pathlib import Path

import numpy as np
import pytest

from elesim_pilot.slam.export import export_environment
from elesim_protocol.environment_artifact import EnvironmentArtifact
from workbench.research.analysis.slam_genesis_texture import score


K = np.array([[260., 0., 159.5], [0., 260., 119.5], [0., 0., 1.]])
BOUNDS = np.array([[-2., -2., 0.], [2., 2., 2.]])
PIXELS = 240 * 320


def _reference(root, *, camera=None, bgr=None, depth=None):
    if camera is None:
        camera = np.eye(4)
        camera[2, 3] = 1.
    if bgr is None:
        bgr = np.full((240, 320, 3), 20, np.uint8)
    if depth is None:
        depth = np.ones((240, 320), np.float32)
    path = root / "views.npz"
    np.savez_compressed(path, cameras=camera[None], K=K, bounds=BOUNDS,
                        bgr=bgr[None], depth_m=depth[None])
    return path


def _export(root: Path, *, value=20, z=2., left=-1., seen=True):
    # Axis-aligned ceiling facing the camera. Export applies the 32 cm spawn
    # transform. Applying it twice during scoring would fail every depth test.
    transform = np.eye(4)
    transform[2, 3] = .32
    vertices = np.array([[left, -1., z], [left, 1., z], [1., 1., z], [1., -1., z]])
    faces = np.array([[0, 1, 2], [0, 2, 3]])
    uv = np.array([[[0., 0.], [0., 1.], [1., 1.]], [[0., 0.], [1., 1.], [1., 0.]]])
    atlas = np.full((8, 8, 3), value, np.uint8)
    manifest = export_environment(root / "bundle", vertices - transform[:3, 3], faces,
        atlas, uv, np.full(2, seen, bool), world_from_map=transform, trajectory=np.eye(4)[None],
        calibration_id="test", sensor="lidar")
    report = dict(scene="bundle/scene.json", revision=EnvironmentArtifact.load(manifest).revision,
                  world_from_map=transform.tolist())
    (root / "report.json").write_text(json.dumps(report))
    return root


def test_common_pixel_errors_use_same_support_and_allow_paint_offset(tmp_path):
    image = np.full((240, 320, 3), 20, np.uint8)
    image[:, :160] = 100
    reference = _reference(tmp_path, bgr=image, depth=np.full((240, 320), .9995, np.float32))
    result = score(reference, {"full": _export(tmp_path / "full"),
                               "right": _export(tmp_path / "right", left=0., value=60)})
    a, b = result["policies"].values()
    assert result["eligible_pixels"] == PIXELS and result["meaningful_detail"]
    assert result["detail_pixels"] == 4 * 240
    assert a["geometry_consistent"]["pixels"] == PIXELS
    assert a["observed"]["mae_bgr"] == 40
    assert a["observed"]["rmse_bgr"] == pytest.approx(np.sqrt(3200))
    assert b["observed"]["fraction"] == .5
    assert a["common"]["pixels"] == b["common"]["pixels"] == PIXELS // 2
    assert a["common_consistent"]["mae_bgr"] == 0
    assert b["common_consistent"]["mae_bgr"] == 40
    assert b["common_detail"]["fraction"] == .5
    json.dumps(result, allow_nan=False)


def test_reject_robot_foreground_and_missing_depth_without_creating_detail(tmp_path):
    image = np.full((240, 320, 3), 20, np.uint8)
    image[:, :80] = 250
    depth = np.ones((240, 320), np.float32)
    depth[:, :60] = .5
    depth[:, 60:70] = np.nan
    depth[:, 70:80] = 0
    reference = _reference(tmp_path, bgr=image, depth=depth)
    result = score(reference, {"fixed": _export(tmp_path / "fixed")})
    assert result["eligible_pixels"] == PIXELS * 3 // 4
    assert not result["meaningful_detail"] and result["detail_pixels"] == 0
    fixed = result["policies"]["fixed"]
    assert fixed["observed"]["fraction"] == 1.
    assert fixed["observed"]["mae_bgr"] == 0.
    assert fixed["observed_detail"]["mae_bgr"] is None


def test_world_camera_axes_and_weighted_errors_over_unequal_support(tmp_path):
    # The second optical axis points along +X, one metre from the side wall.
    # Half that frame is occluded. No ray in it sees the textured ceiling.
    poses = np.repeat(np.eye(4)[None], 3, axis=0)
    poses[:, 2, 3] = 1.
    poses[1, :3] = [[0, 0, 1, 1], [1, 0, 0, 0], [0, 1, 0, 1]]
    depth = np.ones((3, 240, 320), np.float32)
    depth[1:, :, :160] = .4
    images = np.full((3, 240, 320, 3), 20, np.uint8)
    images[2] = 80
    path = tmp_path / "views.npz"
    np.savez(path, cameras=poses, K=K, bounds=BOUNDS, bgr=images, depth_m=depth)
    result = score(path, {"fixed": _export(tmp_path / "fixed")})
    assert result["eligible_pixels"] == 2 * PIXELS
    assert result["views"][1]["policies"]["fixed"]["geometry"]["pixels"] == 0
    assert result["policies"]["fixed"]["observed"]["fraction"] == .75
    assert result["policies"]["fixed"]["observed"]["mae_bgr"] == 20.


def test_wrong_depth_remains_in_unfiltered_error_and_unseen_surfaces_are_unknown(tmp_path):
    ref = _reference(tmp_path)
    exports = {"fixed": _export(tmp_path / "fixed"),
               "shifted": _export(tmp_path / "shifted", value=90, z=1.8)}
    result = score(ref, exports)
    shifted = result["policies"]["shifted"]
    assert shifted["common"]["mae_bgr"] == 70
    assert shifted["geometry_consistent"]["pixels"] == 0
    assert shifted["observed_consistent"]["mae_bgr"] is None
    assert result["policies"]["fixed"]["common_consistent"]["pixels"] == 0
    exports["unseen"] = _export(tmp_path / "unseen", seen=False)
    result = score(ref, exports)
    unseen = result["policies"]["unseen"]
    assert unseen["geometry_consistent"]["pixels"] == PIXELS
    assert unseen["observed"]["pixels"] == 0
    assert all(policy["common"]["mae_bgr"] is None for policy in result["policies"].values())


def test_reject_outside_camera_and_changed_revision(tmp_path):
    outside = np.eye(4)
    outside[2, 3] = 3.
    models = {"fixed": _export(tmp_path / "fixed")}
    with pytest.raises(ValueError, match="inside room"):
        score(_reference(tmp_path, camera=outside), models)
    report = models["fixed"] / "report.json"
    report.write_text(json.dumps(dict(json.loads(report.read_text()), revision="0"*64)))
    with pytest.raises(ValueError, match="schema 2"):
        score(_reference(tmp_path), models)
