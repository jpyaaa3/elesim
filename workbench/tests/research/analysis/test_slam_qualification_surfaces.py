"""Small synthetic surfaces only. No capture or fixture generator needed."""
import json

import numpy as np
import pytest

from workbench.research.analysis.slam_qualification_surfaces import score


def _archives(root, boxes, points, seq=(1,)):
    truth, estimate = root/"truth.npz", root/"estimate.npz"
    poses = np.repeat(np.eye(4)[None], 2, axis=0)
    poses[1, 0, 3] = .32
    cameras = poses.copy()
    cameras[:, 2, 3] = .20
    cameras[0, :3, :3] = [[0., 0., 1.], [-1., 0., 0.], [0., -1., 0.]]
    # The untracked first tick alone sees the features.
    cameras[1, :3, :3] = np.diag([-1., -1., 1.]) @ cameras[0, :3, :3]
    np.savez(truth, boxes=boxes, bodies=poses, cameras=cameras, image_shape=[240, 320],
             K=[[200., 0., 159.5], [0., 200., 119.5], [0., 0., 1.]])
    # A rigid map gauge different from the first matched body translation.
    transform = np.eye(4)
    transform[:2, :2] = [[0., -1.], [1., 0.]]
    transform[:3, 3] = [1., 2., .5]
    seq = np.asarray(seq, dtype=np.int64)
    bodies = transform @ poses[seq]
    np.savez(estimate, seq=seq, bodies=bodies, uncorrected_bodies=bodies,
             cameras=transform @ cameras[seq], timings_s=np.zeros(len(seq)),
             points=points @ transform[:3, :3].T + transform[:3, 3])
    return truth, estimate


def _objects():
    room = [[-2., -2., -.32], [4., 2., 2.]]
    back = [[[-1.9, y, -.32], [-1.6, y+.1, .9]] for y in np.arange(-1., 1.1, .5)]
    front = [[[2., -.22, -.32], [2.12, -.08, -.18]],
             [[2.12, -.22, -.32], [2.24, -.08, -.04]],
             [[3., .36, .72], [4., .56, .79]]]
    return np.array([room, *back, *front])


def test_tread_heights_marker_geometry_and_unmatched_shelf(tmp_path):
    boxes = _objects()
    # Dense surfaces, one shifted up by 1 cm, the other down by 3 cm.
    x, y = np.mgrid[2.:2.12:.005, -.22:-.08:.005].reshape(2, -1)
    z, u = np.mgrid[21:72, 3:48].reshape(2, -1) / 160
    points = np.vstack([np.column_stack((x, y, x*0-.17)),
                        np.column_stack((x+.12, y, x*0-.07)),
                        np.column_stack((z*0+4.01, u, z))])
    result = score(*_archives(tmp_path, boxes, points), "S10")
    json.dumps(result, allow_nan=False)
    assert result["first_seq"] == 1
    obj = result["objects"]
    low, high = obj["step_low"], obj["step_high"]
    assert low["coverage_2cm"] == 1. and low["visible_m2"] == pytest.approx(.12*.14)
    assert high["coverage_2cm"] == 0. and high["coverage_5cm"] == 1.
    assert low["median_signed_error_m"] == pytest.approx(.01)
    assert high["median_signed_error_m"] == pytest.approx(-.03)
    shelf = obj["shelf"]
    assert shelf["reference_m"] == .72 and shelf["axis"] == "z"
    assert shelf["coverage_5cm"] == 0. and shelf["p95_abs_error_m"] is None
    assert shelf["visible_probes"] > 0 and shelf["p95_m"] > .05
    marker = obj["wall_marker"]
    assert marker["axis"] == "x" and marker["visible_probes"] == 51*11 + 34*11
    assert marker["p95_abs_error_m"] == pytest.approx(.01)
    assert marker["coverage_2cm"] == 1. and marker["covered_m2_5cm"] == marker["visible_m2"]


def test_occluded_target_distinguished_from_visible_but_lost(tmp_path):
    boxes = _objects()
    boxes[1] = [[.8, -.6, -.32], [1., 0., 1.2]]
    result = score(*_archives(tmp_path, boxes, np.empty((0, 3)), seq=()), "S10")
    json.dumps(result, allow_nan=False)
    assert result["first_seq"] is None and result["points"] == 0
    obj = result["objects"]
    assert obj["step_low"]["visible_probes"] == 0
    assert obj["step_high"]["coverage_2cm"] is None
    assert obj["wall_marker"]["visible_m2"] > 0 and obj["wall_marker"]["coverage_5cm"] == 0.
    assert obj["wall_marker"]["p95_m"] is None


def test_wall_quantiles_exclude_slabs_and_use_outward_sign(tmp_path):
    boxes = [[[-2., -2., -.32], [4., 2., 2.]], [[3.9, .5, -.32], [4., .8, 1.]]]
    near = [[3.97, 0., .2], [4.03, 0., .2]] * 10
    outside = [[3.90, .6, .7], [4., 1.98, .3], [4., 0., -.31], [4., 0., 1.99]]
    points = np.array(near + outside + [[1., -2.01, .5]])
    result = score(*_archives(tmp_path, boxes, points), "S07")
    json.dumps(result, allow_nan=False)
    walls = result["walls"]
    assert walls["all"]["points"] == 21 and walls["x_max"]["points"] == 20
    assert walls["x_max"]["thickness_m"] == pytest.approx(.06)
    assert walls["y_min"]["median_signed_error_m"] == pytest.approx(.01)
    assert walls["y_min"]["thickness_m"] is None
    assert walls["x_min"]["p95_abs_error_m"] is None


def test_rejects_unknown_case_unindexed_points_and_duplicate_ticks(tmp_path):
    for seq, case in (((1,), "S02"), ((), "S10"), ((1, 1), "S07")):
        paths = _archives(tmp_path, _objects(), np.zeros((1, 3)), seq=seq)
        with pytest.raises(ValueError):
            score(*paths, case)
