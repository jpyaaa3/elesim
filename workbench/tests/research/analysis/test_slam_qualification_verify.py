"""Handmade sensor streams, pose arrays and a single triangle. No layouts."""
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pytest

from elesim_pilot.slam.export import export_environment
from elesim_pilot.slam.geometry import Wrist
from elesim_pilot.slam.recording import Observation, write_recording
from workbench.research.analysis.slam_qualification import _gates, _loops as score_loops
from workbench.research.analysis.slam_qualification_verify import _loops, verify_case


def _write(path, row):
    path.write_text(json.dumps(row, allow_nan=False))


def _sha(path):
    return sha256(path.read_bytes()).hexdigest()


def _toy(tmp_path, case="S01", *, alter=None, lidar_voxel_m=.04):
    capture, results = tmp_path / "capture", tmp_path / "results"
    labels = capture / "evaluation"
    labels.mkdir(parents=True)
    count = 41 if case == "S09" else 3
    plate = np.eye(4)
    plate[:3, 3] = (.315, 0., .087)
    wrist = Wrist(Path("payload/data/models/arm/default.json"),
                  Path("payload/data/calibration/cameras/zed_mini.hand_eye.json"), plate)
    laser = np.eye(4)
    laser[:3, 3] = (.29, 0., -.05)
    q = np.array([-.07, .01, .02, .05])
    bgr = np.zeros((240, 320, 3), np.uint8)
    k = np.array([[260., 0., 159.5], [0., 260., 119.5], [0., 0., 1.]])
    up = np.array([0., 0., 1.])
    rows = [Observation(i, 1 + i/15, q, bgr, k, up_body=up) for i in range(count)]
    shared = sha256()
    for f in rows:
        for a in (bgr, q, up, k, np.float64(f.stamp)):
            shared.update(a.tobytes())
    digests = {}
    for mode, variant in (("rgbd", "rgbd"), ("stereo", "stereo"), ("lidar", "3072")):
        stream, accepted, failures = [], [], []
        for f in rows:
            i = f.seq
            missing = case == "S09" and (10 <= i < 26 or (mode, i) in (("rgbd", 36), ("stereo", 31)))
            stale = case == "S09" and mode == "lidar" and i == 4
            if missing or stale or (case != "S09" and i == 1):
                failures.append([i, "no constraint"])
            else:
                accepted.append(i)
            if not missing:
                if mode == "lidar":
                    f = replace(f, lidar=np.ones((65, 3), np.float32),
                                lidar_stamp=f.stamp-.2 if stale else None)
                elif mode == "rgbd":
                    f = replace(f, depth_m=np.ones((240, 320), np.float32))
                else:
                    f = replace(f, right_bgr=bgr, right_K=k)
            stream.append(alter(mode, f) if alter else f)
        meta = write_recording(capture / mode, stream, source="synthetic-qualification", boot="trial",
                               calibration=wrist.digest, baseline_m=.063 if mode == "stereo" else None,
                               T_BL=laser if mode == "lidar" else None)
        digests[mode] = meta["sha256"]
        root = results / variant
        root.mkdir(parents=True)
        row = dict(count=count, variant=variant, channels=meta["channels"], sensor_digest=meta["sha256"],
                   shared_sha256=shared.hexdigest(), accepted=accepted, tracked=len(accepted),
                   failures=failures, push_ms=[1.] * count, total_s=1., cpu_s=.8,
                   cpu_through_tracking_s=.2, peak_rss_kib=1024, errors={}, exports={})
        if mode == "lidar" and lidar_voxel_m != .04:
            row["voxel_m"] = lidar_voxel_m
        if case == "S09":
            row["errors"]["graph"] = "no surface observations"
        else:
            row.update(constraints=[dict(seq=[0, 2], delta=np.eye(4).tolist(), recovery=False)], recoveries=[])
            for phase in (("graph", "raw") if case == "S07" else ("graph",)):
                _map(root, phase, row, mode, wrist, q, laser, case == "S07")
        _write(root / "cell.json", row)
    np.savez(labels / "truth.npz", bodies=np.tile(np.eye(4), (count, 1, 1)))
    _write(labels / "parameters.json", dict(layout="toy", case=case, count=count, seed=1, fps=15,
                                              sensors=digests, truth_sha256=_sha(labels / "truth.npz")))
    return capture, results


def _map(root, phase, row, mode, wrist, q, laser, bake):
    path = root / phase
    path.mkdir()
    seq = row["accepted"]
    stamps = [1 + i/15 for i in seq]
    raw = np.tile(np.eye(4), (2, 1, 1))
    raw[1, 0, 3] = .02
    poses = raw.copy() if phase == "raw" else np.tile(np.eye(4), (2, 1, 1))
    cameras = poses @ wrist(q)
    centers = (poses @ laser if mode == "lidar" else cameras)[:, :3, 3]
    points = np.array([[0., 0., 1.], [0., 1., 1.], [1., 0., 1.]])
    np.savez(path / "estimate.npz", seq=np.array(seq, np.uint64), bodies=poses,
             cameras=cameras, uncorrected_bodies=raw, points=points, timings_s=np.zeros(2))
    np.savez(path / "rays.npz", timestamps=stamps, origins=centers[[0, 0, 1]])
    report = dict(mode=mode, frames=row["count"], sensor_digest=row["sensor_digest"],
                  voxel_m=row.get("voxel_m", .04),
                  tracked=2, failed=row["failures"], points=3, min_scans=1, heading_reference="initial_body",
                  gravity_samples=2, gravity_rejected=0, level="gravity", loop_candidates=[[0, 1]],
                  accepted_loops=[[0, 1]] if phase == "graph" else [])
    if mode == "lidar":
        report["icp_points"] = 3072
    _write(path / "report.json", report)
    if bake:
        scene = root / (phase + "-scene")
        scene.mkdir()
        manifest = export_environment(
            scene / "bundle", points, [[0, 1, 2]], np.zeros((8, 8, 3), np.uint8),
            np.array([[[0., 0.], [0., 1.], [1., 0.]]]), np.array([True]),
            world_from_map=np.eye(4), alignment="configured-identity", trajectory=poses,
            camera_trajectory=cameras, timestamps=stamps, sensor=mode, calibration_id=wrist.digest)
        row["exports"][phase] = dict(revision=_sha(manifest), observed_area_m2=.5,
                                     surface_area_m2=.5, patches={}, baked_seq=seq)
        _write(scene / "report.json", dict(
            row["exports"][phase], sensor_digest=row["sensor_digest"], source="synthetic-qualification",
            boot="trial", mode=mode, tracked=2, points=3, world_from_map=np.eye(4).tolist(),
            alignment="configured-identity", surface_voxel_m=.1, hold_out=0, view_stride=1,
            scene="bundle/scene.json", heldout=None,
            input_sha256={p.name: _sha(p) for p in path.iterdir()}))


def test_cell_and_export_chain(tmp_path):
    capture, results = _toy(tmp_path, "S07")
    checked = verify_case(capture, results, ("3072", "rgbd", "stereo"))
    json.dumps(checked, allow_nan=False)
    row = checked["variants"]["3072"]
    assert row["tracked"] == 2 and row["failed"] == 1
    assert row["graph"]["revision"] != row["raw"]["revision"]
    mask = results / "3072/graph-scene/bundle/metadata/observed.u8"
    mask.write_bytes(b"\0")
    with pytest.raises(ValueError, match="digest"):
        verify_case(capture, results, ("3072",))


def test_fixed_control_matches_sensor_only_replay_writer(tmp_path):
    from workbench.research.experiments.slam.qualification_replay import run

    capture, results = _toy(tmp_path)
    run(capture / "rgbd", results / "fixed", "fixed")
    row = verify_case(capture, results, ("fixed",))["variants"]["fixed"]
    assert row["tracked"] == 3 and not row["errors"]
    assert row["graph"]["points"] > 0 and row["raw"] is None


@pytest.mark.parametrize("variant,phase", [("3072", "graph"), ("3072", "raw"), ("rgbd", "graph")])
def test_each_phase_requires_the_declared_sensor_grid(tmp_path, variant, phase):
    capture, results = _toy(tmp_path, "S07", lidar_voxel_m=.02)
    verify_case(capture, results, ("3072", "rgbd", "stereo"), lidar_voxel_m=.02)
    report = results / variant / phase / "report.json"
    data = json.loads(report.read_text())
    data["voxel_m"] = .02 if variant == "rgbd" else .04
    _write(report, data)
    with pytest.raises(ValueError, match="replay summary mismatch"):
        verify_case(capture, results, (variant,), lidar_voxel_m=.02)


def test_alternate_grid_rejected_for_non_lidar_and_unknown_width(tmp_path):
    from workbench.research.experiments.slam.qualification_replay import run

    for variant, width in (("fixed", .02), ("stereo", .02), ("rgbd", .02), ("3072", .03)):
        with pytest.raises(ValueError, match="final map voxel"):
            run(tmp_path, tmp_path / "unused", variant, lidar_voxel_m=width)
        assert not (tmp_path / "unused").exists()


def test_explicit_zero_registration_has_no_fabricated_phase(tmp_path):
    capture, results = _toy(tmp_path, "S09")
    path = results / "rgbd/cell.json"
    row = json.loads(path.read_text())
    row.update(accepted=[], tracked=0, failures=[[i, "rejected"] for i in range(41)],
               errors={"graph": "no tracked observations"})
    _write(path, row)
    checked = verify_case(capture, results, ("rgbd",))["variants"]["rgbd"]
    assert checked["graph"] is None and checked["failed"] == 41


def test_explicit_bake_failure_retains_the_verified_trajectory(tmp_path):
    capture, results = _toy(tmp_path, "S07")
    root = results / "rgbd"
    row = json.loads((root / "cell.json").read_text())
    del row["exports"]["graph"]
    row["errors"]["graph"] = "surface too sparse"
    (root / "graph-scene").rename(tmp_path / "unrelated")
    _write(root / "cell.json", row)
    checked = verify_case(capture, results, ("rgbd",))["variants"]["rgbd"]
    assert checked["graph"]["revision"] is None and checked["graph"]["points"] == 3
    assert checked["errors"] == row["errors"]


@pytest.mark.parametrize("field", ["q", "up_body", "bgr"])
def test_reject_resigned_capture_even_in_unused_mode(tmp_path, field):
    def change(mode, f):
        if mode == "stereo" and f.seq == 1:
            return replace(f, **{field: {"q": f.q+.001, "up_body": np.array([1., 0., 0.]),
                                         "bgr": f.bgr+1}[field]})
        return f

    with pytest.raises(ValueError, match="differs across modes"):
        verify_case(*_toy(tmp_path, alter=change), ("3072",))


def test_outage_schedule_and_explicit_map_failure(tmp_path):
    capture, results = _toy(tmp_path, "S09")
    row = verify_case(capture, results, ("3072", "stereo", "rgbd"))["variants"]["rgbd"]
    assert row["graph"] is None and row["failed"] == 17 and row["errors"]["graph"]
    path = results / "3072/cell.json"
    _write(path, dict(json.loads(path.read_text()), errors={}))
    with pytest.raises(ValueError, match="missing replay"):
        verify_case(capture, results, ("3072",))


def test_reject_repaired_stale_scan(tmp_path):
    capture, results = _toy(tmp_path, "S09", alter=lambda mode, f: replace(f, lidar_stamp=None))
    with pytest.raises(ValueError, match="outage"):
        verify_case(capture, results, ("3072",))


def _outage_graph(variant, split):
    sensor = "lidar" if variant == "3072" else variant
    rules = json.loads(Path("workbench/evidence/curated/planning/slam_goal/qualification_v1.json").read_text())
    dropped = {*range(*rules["outage"]), rules["isolated_drop"][sensor]}
    seq = [i for i in range(41) if i not in dropped]
    event = dict(previous_seq=9, keyframe_seq=0, seq=26, gap_s=(1 + 26/15) - (1 + 9/15),
                 images=17, landmarks=60, median_error_px=.7)
    if split:
        event["reserved_support"] = dict(images=17, landmarks=24, median_error_px=.9)
    candidates = [[seq.index(i), seq.index(26)] for i in (9, 0)]
    report = dict(loop_candidates=candidates, accepted_loops=candidates.copy(), recoveries=[event])
    edges = [dict(seq=[i, 26], recovery=True, delta=np.eye(4).tolist()) for i in (9, 0)]
    row = dict(variant=variant, accepted=seq, constraints=edges, recoveries=[event], graph={}, errors={})
    return report, row, rules


def _score_outage(row, rules):
    sensor = "lidar" if row["variant"] == "3072" else row["variant"]
    truth = np.tile(np.eye(4), (41, 1, 1))
    row["edges"] = score_loops(row["constraints"], truth, rules["sensor"][sensor])
    return _gates("S09", sensor, row, rules)


@pytest.mark.parametrize("variant,split", [("rgbd", False), ("stereo", False), ("3072", False),
                                             ("rgbd", True), ("stereo", True)])
def test_outage_checks_both_measurements_even_when_scan_indices_differ(variant, split):
    report, row, rules = _outage_graph(variant, split)
    _loops(report, row, False)
    assert _score_outage(row, rules)["status"] == "pass"


@pytest.mark.parametrize("split,key,value", [
    (False, "images", 16), (False, "landmarks", 23), (False, "landmarks", 481),
    (False, "median_error_px", 2.5), (False, "median_error_px", False),
    (False, "reserved_support", None), (False, "reserved_support", {}),
    (True, "images", 18), (True, "landmarks", 23), (True, "landmarks", 241),
    (True, "landmarks", 37), (True, "median_error_px", -1),
])
def test_outage_rejects_impossible_image_support(split, key, value):
    report, row, _ = _outage_graph("rgbd", True)
    event = row["recoveries"][0]
    support = event["reserved_support"] if split else event
    support[key] = value
    with pytest.raises(ValueError, match="recovery (image support|landmark partition)"):
        _loops(report, row, False)


def test_lidar_cannot_use_visual_recovery_retry():
    report, row, _ = _outage_graph("3072", True)
    with pytest.raises(ValueError, match="partition"):
        _loops(report, row, False)


def test_outage_unrelated_accepted_loop_cannot_replace_a_recovery_link():
    report, row, rules = _outage_graph("rgbd", True)
    report["loop_candidates"].append([5, 10])
    report["accepted_loops"][1] = [5, 10]
    row["constraints"][1]["seq"] = [5, 26]
    with pytest.raises(ValueError, match="recovery endpoints"):
        _loops(report, row, False)
    assert _score_outage(row, rules)["failed"] == ["verified_recovery"]


def test_outage_graph_rejection_is_valid_evidence_of_algorithm_failure():
    report, row, rules = _outage_graph("stereo", False)
    report["accepted_loops"].pop()
    row["constraints"].pop()
    _loops(report, row, False)
    assert _score_outage(row, rules)["failed"] == ["verified_recovery"]
    row.pop("recoveries")
    row.pop("graph")
    row.update(errors={"graph": "reconstruction failed"}, constraints=[])
    assert _score_outage(row, rules)["failed"] == ["outputs", "verified_recovery"]


@pytest.mark.parametrize("fault", ["accounting", "loop", "timestamp", "origin", "camera",
                                  "raw", "fingerprint", "absent_export"])
def test_modified_evidence_is_rejected(tmp_path, fault):
    capture, results = _toy(tmp_path, "S07")
    root = results / "3072"
    if fault in {"accounting", "loop", "absent_export"}:
        path = root / "cell.json"
        row = json.loads(path.read_text())
        if fault == "accounting":
            row["failures"] = [[2, "no constraint"]]
        elif fault == "loop":
            row["constraints"][0]["seq"] = [0, 1]
        else:
            del row["exports"]["graph"]
        _write(path, row)
    elif fault == "fingerprint":
        path = root / "graph/report.json"
        path.write_text(path.read_text() + "\n")
    else:
        path = root / ("graph/rays.npz" if fault in {"origin", "timestamp"} else "raw/estimate.npz")
        with np.load(path, allow_pickle=False) as archive:
            arrays = dict(archive)
        if fault == "timestamp":
            arrays["timestamps"][1] += .01
        elif fault == "origin":
            arrays["origins"][0] += 1
        elif fault == "camera":
            arrays["cameras"][0, 1, 3] += .01
        else:
            arrays["uncorrected_bodies"][1, 0, 3] += .01
        np.savez(path, **arrays)
    with pytest.raises(ValueError):
        verify_case(capture, results, ("3072",))
