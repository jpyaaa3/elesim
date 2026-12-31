"""Optional RGB-D geometry outside the primary LiDAR footprint."""
import json

import numpy as np
import pytest

from elesim_pilot.slam.inspection import InspectionUnavailable, _DepthVotes, _GapVotes, _away_from_base
from elesim_pilot.slam.recording import Observation, write_recording
from elesim_pilot.slam.reconstruct import reconstruct


def _session(root, offsets, depths, *, fan_x=0., plane=1., camera_z=.5):
    x, y = np.mgrid[-10:11, -10:11].reshape(2, -1) * .02
    points = np.column_stack((x+fan_x, y, np.full(len(x), plane)))
    k = np.array([[110., 0., 32.], [0., 110., 32.], [0., 0., 1.]])
    frames = [Observation(i, float(i), np.zeros(4), np.full((64, 64, 3), 140, np.uint8),
                          k, lidar=points, depth_m=np.broadcast_to(np.float32(z), (64, 64)).copy())
              for i, z in enumerate(depths, 1)]
    meta = write_recording(root/"sensors", frames, source="fixture", boot="gap",
                           calibration="test", baseline_m=None, T_BL=np.eye(4))
    n = len(frames)
    report = dict(mode="lidar", tracked=n, points=len(points), frames=n, sensor_digest=meta["sha256"])
    (root/"report.json").write_text(json.dumps(report))
    poses = np.repeat(np.eye(4)[None], n, axis=0)
    cameras = poses.copy()
    cameras[:, 2, 3] = camera_z
    cameras[:, 0, 3] = offsets
    np.savez(root/"estimate.npz", seq=np.arange(1, n+1), bodies=poses, cameras=cameras, points=points)
    np.savez(root/"rays.npz", origins=np.zeros_like(points), timestamps=np.arange(1., n+1))
    return dict(sensors=root/"sensors", result=root, world_from_map=np.eye(4),
                hold_out=0, surface_voxel=.05, inspection="rgbd")


def test_only_explicit_request_can_add_visual_faces(tmp_path):
    request = _session(tmp_path, [.60, .64, .68, .72], [.5]*4)
    prior = reconstruct(**request, output=tmp_path/"base", optional_inspection=True)
    assert prior["inspection"]["faces"] == 0
    result = reconstruct(**request, output=tmp_path/"gap", wrist_gaps=True)
    assert result["inspection"]["coverage"] == "wrist_gap"
    assert result["inspection"]["observed_faces"] > 0
    assert not result["inspection"]["collision"]
    for file in ("collision/environment.obj", "visual/environment.obj"):
        assert (tmp_path/"base/bundle"/file).read_bytes() == (tmp_path/"gap/bundle"/file).read_bytes()


@pytest.mark.parametrize("offsets,depths", [
    ([.6]*4, [.5]*4),
    ([.6, .605, .61, .615], [.5]*4),
    ([.6, .64, .68, .72], [.5, .5, 0., 0.]),
])
def test_repeated_or_missing_depth_cannot_fill_a_gap(tmp_path, offsets, depths):
    args = _session(tmp_path, offsets, depths)
    with pytest.raises(InspectionUnavailable):
        reconstruct(**args, output=tmp_path/"gap", wrist_gaps=True)
    assert not (tmp_path/"gap").exists()


def test_reserved_image_cannot_supply_third_depth(tmp_path):
    args = _session(tmp_path, [.6, .64, .68], [.5]*3)
    args["hold_out"] = 3
    with pytest.raises(InspectionUnavailable):
        reconstruct(**args, output=tmp_path/"gap", wrist_gaps=True)


def test_free_depth_veto_and_missing_abstention():
    votes = _DepthVotes(np.array([[0., 0., .5]]), .012, reject_free=True)
    for z in (.5, .5, .5, 0., np.nan):
        votes.observe(np.eye(4), np.eye(3), np.array([[z]]))
    assert votes.confirmed()[0]
    votes.observe(np.eye(4), np.eye(3), np.array([[.8]]))
    assert not votes.confirmed()[0]


def test_base_clearance_excludes_interior_of_large_triangles():
    base = np.array([[0., 0., 0.], [3., 0., 0.], [0., 3., 0.]]), np.array([[0, 1, 2]])
    probes = np.array([[1., 1., .049], [1., 1., .051], [-.02, -.02, 0.]])
    assert _away_from_base(probes, base).tolist() == [False, True, False]


def test_existing_occlusion_takes_priority(tmp_path):
    args = _session(tmp_path, [0., .024, .048, .072], [.5]*4, camera_z=1.2)
    standard = reconstruct(**args, output=tmp_path/"standard")
    extra = reconstruct(**args, output=tmp_path/"extra", wrist_gaps=True)
    assert standard["inspection"]["faces"] > 0
    assert extra["inspection"] == {
        **standard["inspection"], "gap_skipped": "insufficient verified wrist-only surface",
    }
    assert extra["revision"] == standard["revision"]


def test_gap_option_requires_explicit_rgbd(tmp_path):
    args = _session(tmp_path, [.6]*3, [.5]*3)
    args["inspection"] = None
    with pytest.raises(ValueError, match="require RGB-D"):
        reconstruct(**args, output=tmp_path/"gap", wrist_gaps=True)


def test_gap_mesh_stays_out_of_lidar_free_space(tmp_path):
    from elesim_protocol.environment_artifact import _visual

    args = _session(tmp_path, [-.06, -.02, .02, .06], [.5]*4, camera_z=0.)
    result = reconstruct(**args, output=tmp_path/"gap", wrist_gaps=True)
    assert result["inspection"]["faces"] > 0
    path = tmp_path/"gap/bundle/inspection/environment.obj"
    vertices, faces = _visual(path.read_bytes())
    # The fan reaches +/-20 cm at 1 m. At half range its central 16 cm
    # square is known free. Any retained triangle must stay outside it.
    xy = vertices[faces, :2]
    assert np.all(((xy.min(axis=1) > .08) | (xy.max(axis=1) < -.08)).any(axis=1))


def test_gap_mesh_preserves_unseen_strip(tmp_path):
    from elesim_protocol.environment_artifact import _visual

    depth = np.full((64, 64), .5, np.float32)
    depth[24:41] = 0.
    args = _session(tmp_path, [.6, .64, .68, .72], [depth]*4)
    reconstruct(**args, output=tmp_path/"gap", wrist_gaps=True)
    path = tmp_path/"gap/bundle/inspection/environment.obj"
    vertices, faces = _visual(path.read_bytes())
    y = vertices[faces, 1]
    above, below = y.min(axis=1) > .03, y.max(axis=1) < -.03
    assert above.any() and below.any()
    assert (above | below).all()


def test_hidden_and_gap_surfaces_have_separate_topology(tmp_path):
    from elesim_protocol.environment_artifact import _visual

    args = _session(tmp_path, [0., .04, .08, .12, .56, .60, .64, .68], [.5]*8, camera_z=1.2)
    standard = reconstruct(**args, output=tmp_path/"standard")
    mixed = reconstruct(**args, output=tmp_path/"mixed", wrist_gaps=True)
    report = mixed["inspection"]
    assert report["coverage"] == "hidden_and_wrist_gap"
    n = report["hidden_faces"]
    assert n == standard["inspection"]["faces"] > 0
    assert report["faces"] == n + report["gap"]["faces"] > n
    assert report["gap"]["observed_faces"] > 0

    def geometry(name):
        return _visual((tmp_path/name/"bundle/inspection/environment.obj").read_bytes())

    old, original = geometry("standard")
    vertices, faces = geometry("mixed")
    np.testing.assert_array_equal(old[original], vertices[faces[:n]])
    assert vertices[faces[n:], 0].min() > old[:, 0].max() + .05
    for path in ("collision/environment.obj", "visual/environment.obj", "visual/atlas_000.png"):
        assert (tmp_path/"standard/bundle"/path).read_bytes() == (tmp_path/"mixed/bundle"/path).read_bytes()


def test_sloped_triangle_does_not_occupy_its_whole_box():
    base = np.array([[.53, .05, .14], [.75, .05, 0.], [.75, -.05, 0.]]), np.array([[0, 1, 2]])
    probes = np.array([[.54, .05, 0.], [.74, .04, .01], [.75, .08, .03], [.75, .09, .04]])
    assert _away_from_base(probes, base).tolist() == [True, False, False, True]


def _observe(votes, offset, row, *, alternate=False):
    pose = np.eye(4)
    pose[0, 3] = offset
    k = np.array([[1., 0., 1.], [0., 1., 0.], [0., 0., 1.]])
    votes.observe(pose, k, np.array([[0., *row]]), alternate=alternate)


def test_missing_pixel_can_use_another_pose_without_double_counting():
    votes = _GapVotes(np.array([[0., 0., 1.], [1., 0., 1.]]), .012)
    # An earlier alternate cannot consume a later primary's baseline.
    _observe(votes, .075, [1., 1.], alternate=True)
    _observe(votes, .08, [0., 1.3])
    _observe(votes, .00, [1., 1.])
    _observe(votes, .04, [1., 1.])
    for _ in range(3):
        _observe(votes, .082, [1., 1.], alternate=True)
    for _ in range(2):
        assert votes.confirmed().tolist() == [True, False]
        assert votes.extra_votes == 1
        assert votes.valid.tolist() == [3, 3]
        assert votes.matches.tolist() == [3, 2]
        assert votes.free.tolist() == [False, True]


def test_alternate_depth_must_respect_baseline_and_free_space():
    votes = _GapVotes(np.array([[0., 0., 1.]]), .012)
    for x in (0., .04):
        _observe(votes, x, [1.])
    _observe(votes, .069, [1.], alternate=True)
    assert not votes.confirmed()[0]
    _observe(votes, .08, [1.], alternate=True)
    assert votes.confirmed()[0]
    _observe(votes, .12, [1.2], alternate=True)
    assert not votes.confirmed()[0]


def test_alternate_views_share_the_128_image_limit():
    votes = _GapVotes(np.array([[0., 0., 1.]]), .012)
    for i in range(128):
        _observe(votes, .04, [1.], alternate=i > 0)
    with pytest.raises(ValueError, match="128"):
        _observe(votes, .08, [1.], alternate=True)
