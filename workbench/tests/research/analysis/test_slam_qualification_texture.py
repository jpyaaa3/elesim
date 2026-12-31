"""Tiny analytic view pairs, without any qualification recordings."""
import json

import numpy as np
import pytest

from elesim_pilot.slam.export import export_environment
from elesim_protocol.environment_artifact import EnvironmentArtifact
from workbench.research.analysis.slam_qualification_texture import score


_SHAPE = (240, 320)
_N = 240*320
_K = np.array([[260., 0., 159.5], [0., 260., 119.5], [0., 0., 1.]])


def _views(path, image, depth, **extra):
    n = len(image)
    np.savez_compressed(path, K=_K, cameras=np.tile(np.eye(4), (n, 1, 1)),
                        bgr=image, depth_m=depth, **extra)
    return path


def _plane(root, value, *, sensor="lidar", z=1., half=False, observed=True, spawn=.32):
    # UVs span the outer pixel edges, so integer pixel centres sample exactly.
    x, y = z * np.array([160, 120])/260.
    left = 0. if half else -x
    vertices = np.array([[left, -y, z], [left, y, z], [x, y, z], [x, -y, z]])
    uv = np.array([[[0., 1.], [0., 0.], [1., 0.]], [[0., 1.], [1., 0.], [1., 1.]]])
    placement = np.eye(4)
    placement[2, 3] = spawn
    atlas = np.broadcast_to(np.asarray(value, np.uint8), (*_SHAPE, 3)).copy()
    path = export_environment(root / "bundle", vertices - placement[:3, 3],
                              [[0, 1, 2], [0, 2, 3]], atlas, uv, np.full(2, observed, bool),
                              world_from_map=placement, trajectory=np.eye(4)[None],
                              calibration_id=sensor + "-cal", sensor=sensor)
    report = dict(scene="bundle/scene.json", revision=EnvironmentArtifact.load(path).revision,
                  world_from_map=placement.tolist())
    (root / "report.json").write_text(json.dumps(report))
    return root


def test_interior_surface_and_wrong_side_of_occlusion_are_kept(tmp_path):
    image = np.full((1, *_SHAPE, 3), 20, np.uint8)
    depth = np.ones((1, *_SHAPE), np.float32)
    depth[:, :, 160:] = 2.
    image[:, :, 160:] = 100
    reference = _views(tmp_path / "ref.npz", image, depth)
    result = score(reference, {"front": _plane(tmp_path / "front", 20),
                               "back": _plane(tmp_path / "back", 100, z=2.)})
    front, back = result["exports"].values()
    assert result["eligible_pixels"] == _N and result["unsupported_area_pixels"] == 0
    assert result["reference_area_m2"] == pytest.approx(_N*2.5/260**2)
    assert front["observed_consistent"]["fraction"] == .5
    assert front["observed_consistent"]["area_fraction"] == pytest.approx(.2)
    assert front["false_fill"]["pixels"] == back["behind"]["pixels"] == _N//2
    assert front["common"]["mae_bgr"] == 40.
    assert front["common_consistent"]["mae_bgr"] is None
    edge = result["views"][0]["exports"]["front"]["edge"]
    assert edge["pixels"] == edge["tested"] == 480
    assert edge["contaminated"] == 240 and edge["fraction"] == .5
    json.dumps(result, allow_nan=False)


def test_mixed_sensors_common_support_with_per_channel_errors_and_repeated_views(tmp_path):
    image = np.full((2, *_SHAPE, 3), 10, np.uint8)
    image[:, :, :160] = 75
    reference = _views(tmp_path / "ref.npz", image, np.ones((2, *_SHAPE)))
    result = score(reference, {
        "laser": _plane(tmp_path / "a", (20, 30, 40)),
        "depth": _plane(tmp_path / "b", 10, half=True, sensor="rgbd"),
        "pair": _plane(tmp_path / "c", 10, sensor="stereo", z=1.02),
    })
    a, b, c = result["exports"].values()
    assert result["reference_area_m2"] == pytest.approx(2*_N/260**2)
    assert b["missing_geometry_pixels"] == b["missing_observed_pixels"] == _N
    assert c["geometry_consistent"]["fraction"] == 1.
    assert a["common_consistent"]["pixels"] == _N
    assert a["common"]["mae_per_channel_bgr"] == [10., 20., 30.]
    assert a["common"]["mae_bgr"] == 20. and b["common"]["mae_bgr"] == 0.
    assert a["edge"]["fraction"] is None
    assert b["reprojection"]["median_px"] is None


def test_unobserved_geometry_blocks_without_texture_credit(tmp_path):
    image = np.full((1, *_SHAPE, 3), 127, np.uint8)
    reference = _views(tmp_path / "ref.npz", image, np.ones((1, *_SHAPE)))
    report = score(reference, {"unknown": _plane(tmp_path / "a", 127, observed=False, z=.9)})
    model = report["exports"]["unknown"]
    assert model["geometry"]["pixels"] == model["unobserved_false_fill"]["pixels"] == _N
    assert model["observed"]["pixels"] == 0 and model["common"]["mae_bgr"] is None
    assert model["reprojection"]["matched"] == 0


def test_mutual_detail_matches_detect_known_pixel_shift_without_refitting(tmp_path):
    image = np.random.default_rng(44).integers(0, 256, (1, *_SHAPE, 3), dtype=np.uint8)
    reference = _views(tmp_path / "ref.npz", image, np.ones((1, *_SHAPE)))
    shifted = _plane(tmp_path / "shifted", np.roll(image[0], 2, axis=1))
    aligned = _plane(tmp_path / "aligned", image[0])
    a, b = score(reference, dict(original=aligned, shifted=shifted))["exports"].values()
    assert a["common"]["mae_bgr"] == 0 and a["reprojection"]["median_px"] == 0.
    assert b["common"]["mae_bgr"] > 30
    assert b["reprojection"]["matched"] >= 6 and b["reprojection"]["median_px"] == 2.


def test_reject_mismatched_placement_and_unexpected_ground_truth(tmp_path):
    image = np.zeros((1, *_SHAPE, 3), np.uint8)
    depth = np.ones((1, *_SHAPE))
    models = {"a": _plane(tmp_path / "a", 0), "b": _plane(tmp_path / "b", 0, spawn=0.)}
    with pytest.raises(ValueError, match="placement"):
        score(_views(tmp_path / "a.npz", image, depth), models)
    with pytest.raises(ValueError, match="archive"):
        score(_views(tmp_path / "b.npz", image, depth, boxes=np.zeros((1, 2, 3))), models)
    depth[0, 0, 0] = 0.
    with pytest.raises(ValueError, match="positive"):
        score(_views(tmp_path / "c.npz", image, depth), models)
