"""Independent checks on fusion attribution, false additions and frame identity."""
from hashlib import sha256
import json

import numpy as np
import pytest

from workbench.research.analysis.slam_pipe_score import main, score


def fixture(root, *, photos=False):
    ref, lidar, inspection = (root/d for d in ("evaluation", "lidar", "detail"))
    for directory in (ref, lidar, inspection):
        directory.mkdir()
    samples = np.array([[1.5, 0., .5], [1.5, 0., -.5], [2., 0., 0.], [1.5, .5, 0.]])
    seen = np.array([True, False, False, False])
    wrist = np.array([True, True, True, False])
    np.savez(ref/"inspection.npz", points=samples, face=[1, 0, 4, 3], area_m2=[.1, .2, .3, .4],
             lidar_visible=seen, wrist_visible=wrist, wrist_only=wrist & ~seen,
             wrist_by_frame=[wrist, wrist])
    identity = np.repeat(np.eye(4)[None], 2, axis=0)
    bounds = [[1., -.5, -.5], [2., .5, .5]]
    np.savez(ref/"truth.npz", bodies=identity, cameras=identity,
             boxes=np.asarray([[[-2., -2., -2.], [3., 2., 2.]], bounds]))
    (ref/"parameters.json").write_text(json.dumps(dict(
        case="pipe", sensors="synthetic", duct_bounds_m=bounds)))
    # Apply a nontrivial gauge to the map, then a separate local camera offset.
    gauge = np.array([[0., -1., 0., 2.], [1., 0., 0., 3.],
                      [0., 0., 1., 4.], [0., 0., 0., 1.]])
    eye = np.eye(4)
    eye[0, 3] = .75
    anchor = gauge @ eye
    np.savez(lidar/"estimate.npz", seq=[0, 1], bodies=gauge @ identity, cameras=anchor @ identity,
             uncorrected_bodies=gauge @ identity, timings_s=[1., 1.],
             points=samples[:1] @ gauge[:3, :3].T + gauge[:3, 3])
    np.savez(lidar/"rays.npz", timestamps=[1., 2.])
    (lidar/"report.json").write_text(json.dumps(dict(mode="lidar", sensor_digest="synthetic")))
    # Duplicate a real patch, include points wrongly labelled as hidden,
    # and put an outlier directly in the open mouth. No cap there.
    points = np.vstack((samples[[1, 1, 0, 3]], [1., 0., 0.], samples[2]))
    points = points[:0] if photos else points
    n = len(points)
    data = dict(points=points-eye[:3, 3], origins=np.zeros_like(points), rgb=np.zeros_like(points),
                map_from_local=anchor, seq=[0, 1], cameras=identity, stamps=[1., 2.],
                intrinsics=identity[:, :3, :3], added=np.arange(n) < 5,
                support=np.full(n, 2), sight=np.ones(n, dtype=np.uint8))
    np.savez(inspection/"inspection.npz", **data)
    (inspection/"report.json").write_text(json.dumps(dict(
        mode="photos" if photos else "rgbd", sensor_digest="synthetic",
        parent_sha256={p.name: sha256(p.read_bytes()).hexdigest() for p in lidar.iterdir()},
        added=int(data["added"].sum()), points=n)))
    return inspection, data


def test_area_weights_one_gauge_and_only_admitted_supplements(tmp_path):
    inspection, _ = fixture(tmp_path)
    result = score(tmp_path, inspection)
    section = result["measurements"]["2cm"]
    inside = section["coverage"]["interior"]
    assert inside["area_m2"] == 1.
    assert inside["lidar_fraction"] == .1
    assert inside["gain_m2"] == pytest.approx(.6)
    assert section["coverage"]["cap"]["combined_m2"] == 0.
    assert section["coverage"]["wrist_only"]["combined_fraction"] == pytest.approx(.4)
    assert section["false_supplemental"] == dict(count=3, fraction=.6, off_interior=1,
                                                 lidar_visible=1, outside_selected_views=1)
    assert result["residual"]["added_to_interior"]["maximum_m"] == .5
    assert result["new_wrist_visible_after_first_frame_m2"] == 0.


def test_photos_do_not_create_surface_or_overwrite_evidence(tmp_path):
    inspection, _ = fixture(tmp_path, photos=True)
    path = tmp_path/"score.json"
    argv = list(map(str, (tmp_path, inspection, path)))
    main(argv)
    result = json.loads(path.read_text())
    assert result["added"] == 0 and result["residual"]["added_to_interior"] is None
    assert result["measurements"]["2cm"]["coverage"]["interior"]["gain_m2"] == 0.
    with pytest.raises(FileExistsError):
        main(argv)
    with pytest.raises(ValueError, match="overlaps"):
        main([*argv[:2], str(inspection/"score.json")])


@pytest.mark.parametrize("invalid", ["bad_parent", "free", "single", "nan", "pose", "pickle"])
def test_changed_parent_or_invalid_admissions_are_rejected(tmp_path, invalid):
    inspection, data = fixture(tmp_path)
    if invalid == "bad_parent":
        (tmp_path/"lidar/report.json").write_text('{"mode":"lidar","sensor_digest":"synthetic"}')
    elif invalid == "free":
        data["sight"][0] = 2
    elif invalid == "single":
        data["support"][0] = 1
    elif invalid == "nan":
        data["points"][0] = np.nan
    elif invalid == "pose":
        data["map_from_local"][0, 3] += .01
    else:
        data["support"] = np.array([{"unexpected": 1}], object)
    np.savez(inspection/"inspection.npz", **data)
    with pytest.raises(ValueError):
        score(tmp_path, inspection)
