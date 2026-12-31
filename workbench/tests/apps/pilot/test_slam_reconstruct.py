"""Exercise committed sensors through offline texture evaluation and export."""
import json
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from elesim_pilot.slam.inspection import inspect_wrist
from elesim_pilot.slam.reconstruct import reconstruct
from elesim_pilot.slam.recording import Observation, write_recording
from elesim_pilot.slam.replay import replay
from elesim_protocol.environment_artifact import EnvironmentArtifact


def _record(root):
    # This recording has no ZED depth channel. The held-out image alone is red.
    x, y = np.mgrid[-2:3, -2:3].reshape(2, -1) * .1
    points = np.column_stack((x, y, np.ones(len(x))))
    K = np.array([[80., 0, 32.], [0., 80., 32.], [0., 0., 1.]])
    frames = [Observation(seq, time, np.zeros(4), np.full((64, 64, 3), color, np.uint8),
                          K, lidar=points)
              for seq, time, color in [(1, .1, (200, 0, 0)), (2, .2, (0, 255, 0)),
                                       (3, .3, (0, 0, 200)), (4, .4, (200, 0, 0))]]
    meta = write_recording(root / "sensors", frames, source="fixture", boot="test",
                           calibration="known", baseline_m=None, T_BL=np.eye(4))
    report = dict(mode="lidar", tracked=3, points=len(points), frames=4, sensor_digest=meta["sha256"])
    (root / "report.json").write_text(json.dumps(report))
    poses = np.repeat(np.eye(4)[None], 3, axis=0)
    np.savez(root / "estimate.npz", seq=[1, 3, 4], bodies=poses, cameras=poses, points=points)
    np.savez(root / "rays.npz", origins=np.zeros_like(points), timestamps=[.1, .3, .4])


def test_bake_uses_only_tracked_training_rgb_and_reports_unseen_area(tmp_path):
    _record(tmp_path)
    target = tmp_path / "bake"
    report = reconstruct(tmp_path / "sensors", tmp_path, target, world_from_map=np.eye(4),
                         hold_out=2, view_stride=3)
    assert report["baked_seq"] == [1]
    assert report["observed_area_m2"] == pytest.approx(.16)
    assert report["observed_area_fraction"] == pytest.approx(1)
    stats = report["heldout"]
    assert 0 < stats["fraction"] < 1
    assert stats["mae_bgr"] == pytest.approx(400 / 3)
    assert [row["seq"] for row in stats["views"]] == [3]
    comparison = cv2.imread(str(target / stats["views"][0]["comparison"]))
    assert comparison.shape == (64, 192, 3)
    assert comparison[32, 32].tolist() == [0, 0, 200]
    assert comparison[32, 96].tolist() == [200, 0, 0]
    assert comparison[32, 160].tolist() == [200, 0, 200]
    assert EnvironmentArtifact.load(target / report["scene"]).revision == report["revision"]
    with pytest.raises(FileExistsError):
        reconstruct(tmp_path / "sensors", tmp_path, target, world_from_map=np.eye(4))


@pytest.mark.parametrize("change", ["metadata", "untracked", "timestamp"])
def test_rejects_replay_or_sensor_drift_before_publishing(tmp_path, change):
    _record(tmp_path)
    if change == "metadata":
        path = tmp_path / "report.json"
        path.write_text(json.dumps(dict(json.loads(path.read_text()), sensor_digest="different")))
    elif change == "untracked":
        (tmp_path / "sensors/000001.frame").write_bytes(b"changed")
    else:
        np.savez(tmp_path / "rays.npz", origins=np.zeros((25, 3)), timestamps=[.1, .31, .4])
    with pytest.raises(ValueError, match="digest|timestamp"):
        reconstruct(tmp_path / "sensors", tmp_path, tmp_path / "out", world_from_map=np.eye(4))
    assert not (tmp_path / "out").exists()


def _gapped(root, *, missing_q=(0, 3), photos=True, offset=0):
    # Rows 2 and 5 have valid photos exactly at the 10 ms skew limit.
    # Row 1 is posed with no image, row 4 has a stale image.
    seq = np.arange(101, 113, 2, dtype=np.uint64) + np.uint64(offset)
    x, y = np.mgrid[-2:3, -2:3].reshape(2, -1) * .1
    points = np.column_stack((x, y, np.ones(len(x))))
    K = np.array([[80., 0, 32.], [0., 80., 32.], [0., 0., 1.]])
    frames = []
    keep = np.ones(len(seq), bool)
    keep[list(missing_q)] = False
    for i, key in enumerate(seq):
        capture = {}
        if photos and i in (2, 4, 5):
            capture.update(image_seq=i+40, image_stamp=i+1+{2: .01, 4: .0101, 5: -.01}[i],
                           K=K, bgr=np.full((64, 64, 3), 20*i, np.uint8),
                           depth_m=np.ones((64, 64)))
        q = np.zeros(4) if keep[i] else None
        frames.append(Observation(int(key), i+1., q, lidar=np.tile(points, (3, 1)), **capture))
    meta = write_recording(root / "sensors", frames, source="fixture", boot="test",
                           calibration="known", lidar_calibration="laser",
                           baseline_m=None, T_BL=np.eye(4))
    report = dict(mode="lidar", tracked=len(seq), points=len(points),
                  frames=len(seq), sensor_digest=meta["sha256"])
    bodies = np.repeat(np.eye(4)[None], len(seq), axis=0)
    cameras = bodies.copy()
    cameras[:, 0, 3] = np.arange(len(seq)) * .01
    fields = dict(seq=seq, bodies=bodies, cameras=cameras[keep], points=points)
    if missing_q:
        report.update(camera_nodes=int(keep.sum()))
        fields.update(camera_seq=seq[keep])
    (root / "report.json").write_text(json.dumps(report))
    np.savez(root / "estimate.npz", **fields)
    np.savez(root / "rays.npz", origins=np.zeros_like(points), timestamps=np.arange(1., 7.))
    return fields


def test_only_timed_posed_images_take_training_and_holdout_slots(tmp_path):
    _gapped(tmp_path)
    target = tmp_path / "bake"
    report = reconstruct(tmp_path / "sensors", tmp_path, target, world_from_map=np.eye(4),
                         hold_out=2, view_stride=2)
    assert report["tracked"] == 6 and report["baked_seq"] == [105]
    assert report["unavailable_camera_poses"] == 2 and report["unavailable_rgb_views"] == 4
    assert report["observed_faces"] > 0
    assert [row["seq"] for row in report["heldout"]["views"]] == [111]
    assert report["heldout"]["mae_bgr"] == pytest.approx(60.)
    scene = EnvironmentArtifact.load(target / report["scene"])
    path = json.loads(scene.trajectory_file.read_text())
    assert len(path["world_from_body"]) == 6 and path["world_from_camera"] is None
    assert path["timestamps"] == list(range(1, 7))


@pytest.mark.parametrize("missing_q", [(), tuple(range(6))])
def test_lidar_without_photos_exports_neutral_unobserved_surface(tmp_path, missing_q):
    result = tmp_path / "result"
    result.mkdir()
    _gapped(result, missing_q=missing_q, photos=False)
    target = tmp_path / "bake"
    report = reconstruct(result / "sensors", result, target, world_from_map=np.eye(4))
    assert report["baked_seq"] == [] and report["heldout"] is None
    assert report["unavailable_camera_poses"] == len(missing_q)
    assert report["unavailable_rgb_views"] == 6
    assert report["observed_faces"] == report["observed_area_m2"] == 0
    assert report["observed_area_fraction"] == 0. and report["surface_area_m2"] > 0.
    assert np.all(cv2.imread(str(target / "bundle/visual/atlas_000.png")) == 127)
    assert (target / "bundle/metadata/observed.u8").read_bytes() == bytes(report["faces"])
    scene = EnvironmentArtifact.load(target / report["scene"])
    path = json.loads(scene.trajectory_file.read_text())
    assert len(path["world_from_body"]) == 6
    if missing_q:
        assert path["world_from_camera"] is None
    else:
        assert len(path["world_from_camera"]) == 6
    with pytest.raises(ValueError, match="no synchronized"):
        inspect_wrist(result / "sensors", result, tmp_path / "photos", mode="photos")
    assert not (tmp_path / "photos").exists()


def test_inspection_uses_first_retained_photo_and_only_corresponding_local_poses(tmp_path):
    result = tmp_path / "parent"
    result.mkdir()
    _gapped(result)
    target = tmp_path / "inspection"
    report = inspect_wrist(result / "sensors", result, target, mode="rgbd", verify_depth=True)
    assert report["anchor_seq"] == 105 and report["views"] == 2 and report["skipped_views"] == 4
    assert report["samples_per_view"] == [4096, 4096] and report["added"] == 0
    assert sorted(p.name for p in (target / "photos").iterdir()) == ["105.png", "111.png"]
    with np.load(target / "inspection.npz", allow_pickle=False) as data:
        assert data["seq"].tolist() == [105, 111] and data["stamps"].tolist() == [3., 6.]
        assert data["map_from_local"][0, 3] == pytest.approx(.02)
        np.testing.assert_allclose(data["cameras"][:, 0, 3], [0., .03])
        assert data["intrinsics"].shape == (2, 3, 3)
    with pytest.raises(ValueError, match="no synchronized"):
        inspect_wrist(result / "sensors", result, tmp_path / "stale", mode="photos",
                      first=107, last=109)
    assert not (tmp_path / "stale").exists()


def test_inspection_slices_uint64_frame_ids_without_rounding_them(tmp_path):
    result = tmp_path / "parent"
    result.mkdir()
    base = 2**57
    _gapped(result, offset=base)
    target = tmp_path / "detail"
    report = inspect_wrist(result / "sensors", result, target, mode="photos",
                           first=base+111, last=base+111)
    assert report["anchor_seq"] == base+111 and report["views"] == 1
    assert report["points"] == 0
    with np.load(target / "inspection.npz", allow_pickle=False) as data:
        assert data["seq"].tolist() == [base+111]


def test_actual_blind_replay_with_no_arm_or_grab_exports_body_geometry(tmp_path):
    sensors, result, target = (tmp_path / sub for sub in ("record", "lidar", "bake"))
    x, y = np.mgrid[-4:5, -4:5].reshape(2, -1) * .1
    cloud = np.column_stack((x, y, np.ones(len(x))))
    write_recording(sensors, [Observation(7, 1., lidar=cloud)], source="fixture", boot="test",
                    calibration="known", lidar_calibration="laser", baseline_m=None, T_BL=np.eye(4))
    # With no q, neither the tracker nor reintegration may call wrist FK.
    stats = replay(sensors, result, SimpleNamespace(digest="known"), "lidar")
    assert stats["tracked"] == 1 and stats["camera_nodes"] == 0
    report = reconstruct(sensors, result, target, world_from_map=np.eye(4))
    assert report["faces"] > 0 and report["observed_faces"] == 0
    assert report["unavailable_camera_poses"] == 1


@pytest.mark.parametrize("change", ["duplicate", "backwards", "untracked", "wrong_arm",
                                    "noninteger", "pose", "count", "missing_summary"])
def test_partial_camera_trajectory_requires_exact_measured_arm_indices(tmp_path, change):
    fields = _gapped(tmp_path)
    indices = fields["camera_seq"]
    if change == "duplicate":
        indices[0] = indices[1]
    elif change == "backwards":
        indices[:2] = indices[1::-1]
    elif change == "untracked":
        indices[0] = 102
    elif change == "wrong_arm":
        indices[0] = 101
    elif change == "noninteger":
        fields["camera_seq"] = indices.astype(float)
    elif change == "pose":
        fields["cameras"][0, 0, 0] = -1.
    elif change == "count":
        fields["cameras"] = fields["cameras"][:-1]
    else:
        path = tmp_path / "report.json"
        report = json.loads(path.read_text())
        del report["camera_nodes"]
        path.write_text(json.dumps(report))
    np.savez(tmp_path / "estimate.npz", **fields)
    with pytest.raises(ValueError, match="camera"):
        reconstruct(tmp_path / "sensors", tmp_path, tmp_path / "bake", world_from_map=np.eye(4))
    assert not (tmp_path / "bake").exists()


@pytest.mark.parametrize("mode", ["rgbd", "stereo"])
def test_inspection_unavailable_with_only_colour_keeps_destination_empty(tmp_path, mode):
    _record(tmp_path)
    with pytest.raises(ValueError, match="missing auxiliary wrist"):
        reconstruct(tmp_path / "sensors", tmp_path, tmp_path / "extra", world_from_map=np.eye(4),
                    inspection=mode)
    assert not (tmp_path / "extra").exists()


def test_inspection_bakes_after_tracking_and_leaves_primary_files_intact(tmp_path):
    # A narrow beam fan hits a plane at z=1. Camera already inside the cavity
    # sees a different plane at z=1.7. Frame 4 is reserved for evaluation.
    from elesim_protocol.environment_artifact import FILES

    x, y = np.mgrid[-10:11, -10:11].reshape(2, -1) * .02
    points = np.column_stack((x, y, np.ones(len(x))))
    K = np.array([[110., 0, 32.], [0., 110., 32.], [0., 0., 1.]])
    sensors = tmp_path / "sensors"
    frames = [Observation(i, float(i), np.zeros(4),
                          np.full((64, 64, 3), (180, 0, 0) if i != 4 else (0, 0, 240), np.uint8),
                          K, lidar=points, depth_m=np.full((64, 64), .5, np.float32))
              for i in range(1, 6)]
    meta = write_recording(sensors, frames, source="fixture", boot="test",
                           calibration="known", baseline_m=None, T_BL=np.eye(4))
    report = dict(mode="lidar", tracked=5, points=len(points), frames=5, sensor_digest=meta["sha256"])
    (tmp_path / "report.json").write_text(json.dumps(report))
    poses = np.repeat(np.eye(4)[None], 5, axis=0)
    cameras = poses.copy()
    cameras[:, 2, 3] = 1.2
    cameras[:, 0, 3] = np.arange(5)*.024
    np.savez(tmp_path / "estimate.npz", seq=np.arange(1, 6), bodies=poses,
             cameras=cameras, points=points)
    np.savez(tmp_path / "rays.npz", origins=np.zeros_like(points), timestamps=np.arange(1., 6.))
    world = np.array([[0, -1, 0, 2], [1, 0, 0, 3], [0, 0, 1, 1], [0, 0, 0, 1.]])
    options = dict(world_from_map=world, hold_out=4, surface_voxel=.05)
    prior = reconstruct(sensors, tmp_path, tmp_path / "base", **options)
    result = reconstruct(sensors, tmp_path, tmp_path / "extra", inspection="rgbd", **options)
    assert result["inspection"]["views"] == 4
    assert result["inspection"]["observed_faces"] > 0
    assert result["baked_seq"] == [1, 2, 3, 5]
    assert result["input_sha256"] == prior["input_sha256"]
    assert result["revision"] != prior["revision"]
    assert result["heldout"] == prior["heldout"]
    assert result["heldout"]["compared"] == 0
    combined = result["combined_heldout"]
    assert combined["compared"] > 0 and combined["mae_bgr"] > 100
    assert [view["seq"] for view in combined["views"]] == [4]
    assert (tmp_path/"extra/combined-comparison-4.png").is_file()
    scene = tmp_path / "extra/bundle/scene.json"
    base = json.loads((tmp_path / "base/bundle/scene.json").read_text())
    data = json.loads(scene.read_text())
    assert {role: data["files"][role] for role in FILES} == base["files"]
    assert data["inspection"]["estimate_sha256"] == result["input_sha256"]["estimate.npz"]
    layer = EnvironmentArtifact.load(scene).inspection_file
    vertices = np.array([line.split()[1:] for line in layer.read_text().splitlines()
                         if line.startswith("v ")], float)
    np.testing.assert_allclose(vertices[:, 2], 2.7, atol=1e-5)
    assert np.all(abs(vertices[:, :2]-[2, 3]) < .27)
    atlas = cv2.imread(str(layer.parent / "atlas_000.png"))
    assert atlas[:, :, 0].max() == 180 and atlas[:, :, 2].max() <= 127


def test_ground_filter_requires_z_up_and_reports_edits(tmp_path):
    _record(tmp_path)
    target = tmp_path/"out"
    for transform in (np.eye(2), np.eye(4)[[0, 2, 1, 3]]):
        with pytest.raises(ValueError, match="Z-up"):
            reconstruct(tmp_path/"sensors", tmp_path, target, world_from_map=transform,
                        smooth_ground=True)
        assert not target.exists()
    report = reconstruct(tmp_path/"sensors", tmp_path, target, world_from_map=np.eye(4),
                         smooth_ground=True)
    # The recorded plane is above the scanner.
    assert report["ground_smoothing"]["adjusted"] == 0
    assert json.loads((target/"report.json").read_text())["ground_smoothing"] == report["ground_smoothing"]
