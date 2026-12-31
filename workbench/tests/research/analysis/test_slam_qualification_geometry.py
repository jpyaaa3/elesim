"""Handmade poses, treads and replay receipts. No qualification layouts."""
import json

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from workbench.research.analysis import slam_qualification_geometry as geo
from workbench.tests.research.analysis.test_slam_qualification_verify import _toy, _write


def _poses(yaw):
    poses = np.tile(np.eye(4), (len(yaw), 1, 1))
    poses[:, :3, :3] = Rotation.from_euler("z", yaw, degrees=True).as_matrix()
    return poses


def test_slew_cancels_body_and_retains_dropped_pairs_with_one_gauge():
    bodies = _poses([0., 20., 45., 85., 90., 120.])
    cameras = bodies @ _poses([0., 0., .5, 1., 1.5, 2.])
    seq = np.array([0, 1, 2, 4, 5], np.uint64)
    offset = _poses([45.])[0]
    offset[:3, 3] = [1., 2., 3.]
    estimated = dict(seq=seq, bodies=offset @ bodies[seq], cameras=offset @ cameras[seq])
    estimated["bodies"][2, 0, 3] += .04
    estimated["cameras"][-1] = estimated["cameras"][-1] @ _poses([2.])[0]
    rows = geo._motion(dict(bodies=bodies, cameras=cameras), estimated, np.linalg.inv(offset))
    assert [(r["possible"], r["valid"], r["missing"]) for r in rows] == [
        (1, 1, 0), (0, 0, 0), (4, 2, 2), (0, 0, 0), (0, 0, 0)]
    assert rows[0]["body_rpe"]["max_m"] == pytest.approx(0.)
    assert rows[1]["body_ate"]["max_m"] is None
    assert rows[2]["body_ate"]["rmse_m"] == pytest.approx(.04 / np.sqrt(2))
    assert rows[2]["body_rpe"]["max_m"] == pytest.approx(.04)
    assert rows[2]["camera_rpe"]["max_deg"] == pytest.approx(2.)
    assert rows[2]["camera_ate"]["max_deg"] == pytest.approx(2.)


def test_stairs_distinct_support_missing_tread_and_false_tilt():
    room = [[-3., -3., -1.], [3., 3., 3.]]
    back = [[[1.5, i*.15, -1.], [1.8, i*.15+.1, .7]] for i in range(6)]
    boxes = np.array([room, *back[:5], [[-.6, -.3, -1.], [0., .3, 0.]],
                      [[0., -.3, -1.], [.6, .3, .14]], back[-1]])
    camera = np.diag([1., -1., -1., 1.])
    camera[2, 3] = 2.
    truth = dict(boxes=boxes, cameras=camera[None], K=geo.verify._K, image_shape=np.array([240, 320]))
    low, high = (geo.surfaces._horizontal(box, 1)[0] for box in boxes[6:8])
    low[:, 2] = .01 + .05 * (low[:, 0] + .3)
    high[:, 2] -= .02
    result = geo._stairs(truth, np.vstack((low, high)))
    assert result["reference_rise_m"] == pytest.approx(.14)
    assert result["rise_error_m"] == pytest.approx(-.03, abs=.001)
    assert result["low"]["flat_tilt_error_deg"] == pytest.approx(np.degrees(np.arctan(.05)))
    assert result["high"]["flat_tilt_error_deg"] == pytest.approx(0.)
    assert result["ramp_error_deg"] is None
    missing = geo._stairs(truth, low)
    assert missing["rise_error_m"] is None and missing["high"]["visible_probes"] > 0
    assert missing["high"]["supported_probes"] == 0 and missing["high"]["flat_tilt_error_deg"] is None


def test_untextured_and_unsupported_first_hits_have_separate_denominators():
    rays = np.array([[[x, 0., 1.] for x in range(5)]])
    camera = np.eye(4)
    camera[0, 3] = 1.
    tree = geo.cKDTree([[1., 0., 1.]])
    reference = np.array([[2., 2., 1., .1, 2.]])
    inverse = np.array([[1., 1., 1., 1., 0.]])
    observed = np.array([[False, True, True, True, False]])
    assert geo._view_fill(reference, inverse, observed, rays, camera, tree) == dict(
        pixels=5, rendered=4, unsupported=3, untextured=1, false_fill=2,
        untextured_false_fill=1, unsupported_false_fill=1)


def _example(tmp_path, monkeypatch):
    # Assemble a complete, small archive from the verifier's two-frame maps.
    src, results = _toy(tmp_path, "S07")
    capture = tmp_path / "practice/S07"
    capture.parent.mkdir()
    src.rename(capture)
    root = tmp_path / "run"
    (root / "results").mkdir(parents=True)
    target = root / "results/S07"
    results.rename(target)
    labels = capture / "evaluation"
    poses = _poses([0., 0., 0.])
    np.savez(labels / "truth.npz", bodies=poses, cameras=poses, K=geo.verify._K, image_shape=[240, 320],
             boxes=[[[-2., -2., -1.], [2., 2., 2.]]])
    np.savez(labels / "views.npz", K=geo.verify._K, cameras=poses[:1],
             depth_m=np.full((1, 240, 320), 2.), bgr=np.zeros((1, 240, 320, 3), np.uint8))
    params = labels / "parameters.json"
    spec = geo.verify._json(params)
    spec.update(layout="practice", seed=1907, truth_sha256=geo.verify._digest(labels / "truth.npz"),
                views_sha256=geo.verify._digest(labels / "views.npz"))
    _write(params, spec)
    monkeypatch.setattr(geo, "RULES", tmp_path / "rules.json")
    _write(geo.RULES, dict(seeds=dict(practice=1900), cases=dict(S07=3), bake=["S07"]))
    _write(root / "matrix.json", dict(layout="practice", cases=["S07"], variants=["rgbd", "3072"]))
    cell = geo.verify._json(target / "rgbd/cell.json")
    _write(root / "inputs.json", dict(S07=dict(parameters=geo.verify._digest(params), seed=1907,
                                                sensors=spec["sensors"], shared=cell["shared_sha256"])))
    for variant in ("rgbd", "3072"):
        deps = dict(matrix=geo.verify._digest(root / "matrix.json"), inputs=geo.verify._digest(root / "inputs.json"),
                    case="S07", variant=variant)
        _write(target / variant / "receipt.json", geo._receipt(target / variant, deps))
    return capture, target


def test_separate_graph_and_raw_maps_and_read_only_diagnostics(tmp_path, monkeypatch):
    capture, results = _example(tmp_path, monkeypatch)
    before = geo._receipt(tmp_path, {})
    report = geo.score_case(capture, results, ["rgbd", "3072"])
    json.dumps(report, allow_nan=False)
    assert geo._receipt(tmp_path, {}) == before
    assert report["diagnostic_only"] and "gate" not in report
    for cell in report["variants"].values():
        for phase in ("graph", "raw"):
            row = cell[phase]
            assert row["wrist_slew"][0]["missing"] == 2
            assert row["walls"]["all"]["thickness_m"] is None
            assert row["fill"]["unsupported_false_fill"] > 0
            assert row["fill"]["pixels"] == 240 * 320
            assert row["fill"]["false_fraction_of_unsupported"] == 1.


def test_reject_modified_and_reseated_wrong_mode_evidence(tmp_path, monkeypatch):
    capture, results = _example(tmp_path, monkeypatch)
    with pytest.raises(ValueError, match="variant selection"):
        geo.score_case(capture, results, ["3072", "3072"])
    folder = results / "3072"
    path = folder / "cell.json"
    _write(path, geo.verify._json(results / "rgbd/cell.json"))
    with pytest.raises(ValueError, match="changed replay evidence"):
        geo.score_case(capture, results, ["3072"])
    receipt = folder / "receipt.json"
    _write(receipt, geo._receipt(folder, geo.verify._json(receipt)["dependencies"]))
    with pytest.raises(ValueError, match="cell input mismatch"):
        geo.score_case(capture, results, ["3072"])


def test_missing_final_summary_stops_before_opening_any_capture(tmp_path):
    with pytest.raises(ValueError, match="completed final matrix"):
        geo.score_final(tmp_path, "0"*64)


def test_final_verification_is_mandatory_before_reading_inputs(tmp_path, monkeypatch):
    from workbench.research.experiments.slam import qualification_final

    _write(tmp_path / "summary.json", {})

    def refuse(root, seal, *, verify_only):
        assert verify_only and root == tmp_path and seal == "1"*64
        raise ValueError("invalid sealed receipt")

    monkeypatch.setattr(qualification_final, "run", refuse)
    with pytest.raises(ValueError, match="invalid sealed receipt"):
        geo.score_final(tmp_path, "1"*64)
