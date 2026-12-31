"""Practice orchestration with synthetic packets only. Never open a layout."""
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from elesim_pilot.slam.recording import Observation, write_recording
from workbench.research.experiments.slam import qualification_matrix as matrix
from workbench.research.experiments.slam import qualification_replay as replay_cell


def _write(path, data):
    path.write_text(json.dumps(data, allow_nan=False))


@pytest.mark.parametrize("case", ("S01", "S07", "S10"))
def test_only_planned_sensor_and_bakes_reach_subprocess(case):
    rules = matrix.verify._json(matrix.RULES)
    for variant in rules["variants"]:
        cmd = matrix._command(Path("input"), Path("out"), variant, case, rules)
        sensor = "lidar" if variant.isdecimal() else ("rgbd" if variant == "fixed" else variant)
        assert cmd[3:6] == ["input/" + sensor, "out", variant]
        bake = variant in {"3072", "rgbd", "stereo"} and case in {"S07", "S10"}
        assert ("--bake" in cmd) == bake
        assert ("--raw" in cmd) == (bake and case == "S07")
        assert "evaluation" not in " ".join(cmd)
        assert "--refine-wrist" not in cmd and "--refine-lidar" not in cmd
        refined = matrix._command(Path("input"), Path("out"), variant, case, rules,
                                  refine_wrist=True, refine_lidar=True)
        assert ("--refine-wrist" in refined) == (variant in ("rgbd", "stereo"))
        assert ("--refine-lidar" in refined) == (sensor == "lidar")
        alternate = matrix._command(Path("input"), Path("out"), variant, case, rules, lidar_voxel_m=.02)
        extra = ["--lidar-voxel-m", "0.02"] if sensor == "lidar" else []
        assert alternate == cmd[:6] + extra + cmd[6:]


def test_resume_only_finishes_missing_cells_then_scores_the_exact_matrix(tmp_path, monkeypatch):
    root = tmp_path / "trial"
    cases, variants = ("S02", "S07"), ("rgbd", "3072")
    options = dict(cases=cases, variants=variants, workers=1)
    calls, scored = [], []
    sensors = {"rgbd": "depth", "lidar": "scan"}
    monkeypatch.setattr(matrix, "_source", lambda: {"test.py": "1"})
    monkeypatch.setattr(matrix, "_capture", lambda path, *_: path.mkdir())
    monkeypatch.setattr(matrix, "_inputs", lambda *args: dict(shared="same", sensors=sensors))

    def replay(source, path, variant, case, rules, *, lidar_voxel_m, refine_wrist, refine_lidar):
        assert not refine_wrist and not refine_lidar
        assert lidar_voxel_m == .04
        assert source.name == case
        calls.append((case, variant))
        path.mkdir()
        if len(calls) == 2:
            raise subprocess.TimeoutExpired("probe", 1)
        _write(path / "cell.json", dict(variant=variant, shared_sha256="same",
                                        sensor_digest=sensors[matrix.MODES[variant]]))

    def score(source, results, modes, rules, path, *, lidar_voxel_m):
        assert lidar_voxel_m == .04
        assert len(calls) == 5 and tuple(modes) == variants
        assert {p.name for p in results.iterdir() if not p.name.startswith(".")} == set(variants)
        scored.append(source.name)
        path.mkdir()
        rows = {v: dict(gate=dict(status="fail" if v == "rgbd" else "pass")) for v in modes}
        _write(path / "scores.json", dict(layout="practice", case=source.name,
                                          seed=1900+int(source.name[1:]), variants=rows))

    monkeypatch.setattr(matrix, "_replay", replay)
    monkeypatch.setattr(matrix, "score_case", score)
    with pytest.raises(subprocess.TimeoutExpired):
        matrix.run(root, "all", **options)
    assert not scored and not (root / "results/S02/3072").exists()
    assert list((root / "results/S02").glob(".unfinished-3072-*"))
    with pytest.raises(ValueError, match="incomplete replay"):
        matrix.run(root, "score", resume=True, **options)
    assert not scored
    assert matrix.run(root, "replay", resume=True, **options) == 0
    assert not scored and calls.count(("S02", "rgbd")) == 1
    assert matrix.run(root, "score", resume=True, **options) == 1
    assert matrix.run(root, "all", resume=True, **options) == 1
    assert scored == list(cases) and len(calls) == 5
    summary = matrix.verify._json(root / "summary.json")
    assert not summary["qualification_eligible"] and not summary["full_practice"]
    assert summary["selected_cells"] == 4
    with pytest.raises(ValueError, match="changed practice"):
        matrix.run(root, "score", resume=True, cases=("S02",), variants=variants)
    with pytest.raises(ValueError, match="changed practice"):
        matrix.run(root, "score", resume=True, lidar_voxel_m=.02, **options)
    with pytest.raises(ValueError, match="changed practice"):
        matrix.run(root, "score", resume=True, refine_wrist=True, **options)
    with pytest.raises(ValueError, match="changed practice"):
        matrix.run(root, "score", resume=True, refine_lidar=True, **options)
    (root / "results/S07/rgbd/cell.json").write_text("{}")
    with pytest.raises(ValueError, match="changed evidence"):
        matrix.run(root, "all", resume=True, **options)


def _packets(path):
    labels = path / "evaluation"
    labels.mkdir(parents=True)
    plate = np.eye(4)
    plate[:3, 3] = (.315, 0., .087)
    wrist = matrix.Wrist(matrix._ARM, matrix._EYE, plate)
    q = np.array([-.08, .01, .02, .05])
    bgr = np.zeros((240, 320, 3), np.uint8)
    K = np.array([[260., 0., 159.5], [0., 260., 119.5], [0., 0., 1.]])
    laser = np.eye(4)
    laser[:3, 3] = (.29, 0., -.05)
    frames = [Observation(i, 1 + i/15, q, bgr, K, up_body=np.array([0., 0., 1.])) for i in range(3)]
    # In the body frame x=1.295 and x=1.315 share a 4 cm cell, but
    # occupy distinct 2 cm cells. Two unique returns cannot support ICP.
    cloud = np.ones((128, 3), np.float32)
    cloud[:, 0] = np.tile([1.005, 1.025], 64)
    streams = {"rgbd": dict(depth_m=np.ones((240, 320), np.float32)),
               "stereo": dict(right_bgr=bgr, right_K=K),
               "lidar": dict(lidar=cloud)}
    sensors = {}
    for mode, extra in streams.items():
        info = write_recording(path / mode, (replace(f, **extra) for f in frames),
                               source="synthetic-qualification", boot="trial", calibration=wrist.digest,
                               baseline_m=.063 if mode == "stereo" else None,
                               T_BL=laser if mode == "lidar" else None)
        sensors[mode] = info["sha256"]
    bodies = np.tile(np.eye(4), (3, 1, 1))
    truth = labels / "truth.npz"
    np.savez(truth, bodies=bodies, cameras=bodies @ wrist(q), K=K, image_shape=[240, 320],
             boxes=[[[-2., -2., -2.], [2., 2., 2.]]])
    _write(labels / "parameters.json", dict(layout="practice", case="S01", seed=1901, count=3,
                                            fps=15, sensors=sensors, truth_sha256=sha256(truth.read_bytes()).hexdigest()))


def test_existing_capture_real_subprocess_and_evaluator(tmp_path, monkeypatch):
    rules = matrix.verify._json(matrix.RULES)
    rules["cases"]["S01"] = 3
    monkeypatch.setattr(matrix, "RULES", tmp_path / "toy-rules.json")
    _write(matrix.RULES, rules)
    root, existing = tmp_path / "trial", tmp_path / "practice"
    _packets(existing / "S01")
    options = dict(cases=["S01"], variants=["fixed"], captures=existing)
    assert matrix.run(root, "all", **options) == 0
    assert (root / "scores/S01/verified.json").is_file()
    assert not (root / "practice").exists()
    summary = matrix.verify._json(root / "summary.json")
    assert summary["selected_cells"] == 0 and set(summary["cells"]["S01"]) == {"fixed"}
    plan = matrix.verify._json(root / "matrix.json")
    assert plan["workers"] == 1 and plan["executable"] and plan["numpy"] == np.__version__
    assert plan["origins"]["elesim_pilot.slam.tracker"].endswith("/elesim_pilot/slam/tracker.py")
    with pytest.raises(ValueError, match="changed practice"):
        matrix.run(root, "score", workers=2, resume=True, **options)
    metadata = existing / "S01/evaluation/parameters.json"
    original = matrix.verify._json(metadata)
    for wrong in (dict(layout="wrong"), dict(seed=1902), dict(case="S02")):
        _write(metadata, {**original, **wrong})
        with pytest.raises(ValueError, match="wrong practice capture"):
            matrix.run(root, "score", resume=True, **options)
    _write(metadata, original)
    (existing / "S01/lidar/digests.bin").write_bytes(bytes(96))
    with pytest.raises(ValueError, match="digest"):
        matrix.run(root, "score", resume=True, **options)


def test_practice_flags_pinned_and_checked_for_each_sensor(tmp_path, monkeypatch):
    root = tmp_path/"mat"
    sensors = {"rgbd": "depth", "lidar": "scan"}
    monkeypatch.setattr(matrix, "_source", lambda: {"test.py": "1"})
    monkeypatch.setattr(matrix, "_inputs", lambda *_: dict(shared="same", sensors=sensors))
    calls = []

    def replay(source, path, variant, case, rules, **options):
        command = matrix._command(source, path, variant, case, rules, **options)
        calls.append(variant)
        path.mkdir()
        _write(path/"cell.json", dict(variant=variant, shared_sha256="same",
                                     sensor_digest=sensors[matrix.MODES[variant]],
                                     refine_lidar="--refine-lidar" in command,
                                     refine_wrist="--refine-wrist" in command,
                                     voxel_m=.02 if "--lidar-voxel-m" in command else .04))

    monkeypatch.setattr(matrix, "_replay", replay)
    command = ["matrix", str(root), "replay", "--captures", str(tmp_path/"practice"),
               "--cases", "S07", "--variants", "fixed", "rgbd", "3072", "--lidar-voxel-m", ".02",
               "--refine-wrist", "--refine-lidar"]
    monkeypatch.setattr(sys, "argv", command)
    assert matrix.main() == 0 and calls == ["fixed", "rgbd", "3072"]
    manifest = matrix.verify._json(root/"matrix.json")
    assert manifest["refine_wrist"] and manifest["refine_lidar"]
    path = root/"results/S07/3072"
    cell = matrix.verify._json(path/"cell.json")
    assert cell.pop("refine_lidar") is True and not cell["refine_wrist"]
    _write(path/"cell.json", cell)
    receipt = matrix.verify._json(path/"receipt.json")
    receipt["files"]["cell.json"] = matrix.verify._digest(path/"cell.json")
    _write(path/"receipt.json", receipt)
    with pytest.raises(ValueError, match="wrong replay input"):
        matrix.run(root, "replay", cases=["S07"], variants=calls, captures=tmp_path/"practice",
                   resume=True, lidar_voxel_m=.02, refine_wrist=True, refine_lidar=True)


def test_in_place_lidar_constraints_reach_only_the_graph(tmp_path):
    source, result = tmp_path/"practice/S07", tmp_path/"result"
    _packets(source)
    # Exercise the actual sensor-only process without attempting to texture
    # the two-point synthetic scan. Both saves must share one tracking pass.
    rules = matrix.verify._json(matrix.RULES)
    cmd = matrix._command(source, result, "3072", "S07", rules, lidar_voxel_m=.02, refine_lidar=True)
    cmd.remove("--bake")
    subprocess.run(cmd, check=True, timeout=90)
    row = matrix.verify._json(result/"cell.json")
    assert row["refine_lidar"] and not row["errors"] and "refine_wrist" not in row
    raw, graph = (matrix.verify._json(result/phase/"report.json") for phase in ("raw", "graph"))
    assert "lidar_refinement" not in raw
    assert graph["lidar_refinement"]["sensor_digest"] == row["sensor_digest"]
    assert graph["icp_points"] == 3072 and graph["voxel_m"] == .02
    with np.load(result/"raw/estimate.npz") as before, np.load(result/"graph/estimate.npz") as after:
        for key in ("seq", "uncorrected_bodies", "timings_s"):
            np.testing.assert_array_equal(before[key], after[key])


def test_lidar_refinement_rejects_unrelated_cells_before_opening_them(tmp_path):
    for folder, variant in (("other", "3072"), ("practice", "rgbd"), ("practice", "fixed")):
        with pytest.raises(ValueError, match="practice LiDAR"):
            replay_cell.run(tmp_path/folder/"S01/lidar", tmp_path/"result", variant, refine_lidar=True)
    assert not (tmp_path/"result").exists()


def test_fine_lidar_grid_only_changes_final_map_and_keeps_failures(tmp_path, monkeypatch):
    rules = matrix.verify._json(matrix.RULES)
    rules["cases"]["S01"] = 3
    monkeypatch.setattr(matrix, "RULES", tmp_path / "toy-rules.json")
    _write(matrix.RULES, rules)
    existing = tmp_path / "practice"
    _packets(existing / "S01")
    for name, options, width, points in (("coarse", {}, .04, 1), ("fine", {"lidar_voxel_m": .02}, .02, 2)):
        root = tmp_path / name
        assert matrix.run(root, "all", cases=["S01"], variants=["3072", "fixed"],
                          captures=existing, **options) == 1
        assert matrix.verify._json(root / "matrix.json")["lidar_voxel_m"] == width
        result = root / "results/S01"
        report = matrix.verify._json(result / "3072/graph/report.json")
        assert report["voxel_m"] == width and report["points"] == points
        assert report["min_scans"] == 1 and report["icp_points"] == 3072
        assert matrix.verify._json(result / "fixed/graph/report.json")["voxel_m"] == .04
        row = matrix.verify._json(root / "scores/S01/scores.json")["variants"]["3072"]
        assert row["accepted"] == [0] and row["gate"]["missing_required"] == [1, 2]
        with pytest.raises(ValueError, match="wrong final map voxel"):
            matrix.verify.verify_case(existing / "S01", result, ("3072",),
                                      lidar_voxel_m=.04 if width == .02 else .02)


def test_reject_bad_selection_collisions_and_unowned_resume(tmp_path, monkeypatch):
    root = tmp_path / "matrix"
    monkeypatch.setattr(matrix, "_source", lambda: {})
    for invalid in ({"workers": 5}, {"lidar_voxel_m": .03}, {"cases": ["S02", "S02"]},
                    {"cases": []}, {"variants": ["other"]}, {"variants": ["fixed"], "refine_lidar": True},
                    {"captures": tmp_path / "other"}):
        with pytest.raises(ValueError):
            matrix.run(root, "capture", **invalid)
    assert not root.exists()
    root.mkdir()
    with pytest.raises(FileExistsError):
        matrix.run(root, "capture")
    with pytest.raises(ValueError, match="unrecognized"):
        matrix.run(root, "capture", resume=True)
    assert not list(root.iterdir())


def test_wrong_import_rejected_before_capture(tmp_path, monkeypatch):
    monkeypatch.setattr(matrix.verify, "__file__", str(tmp_path / "other.py"))
    with pytest.raises(ValueError, match="wrong import origin"):
        matrix.run(tmp_path / "trial", "capture")
    assert not (tmp_path / "trial").exists()


@pytest.mark.parametrize("stage", ["capture", "replay", "score", "all"])
def test_stage_cannot_commit_a_source_change_or_resume_after_revert(tmp_path, monkeypatch, stage):
    root = tmp_path / "trial"
    options = dict(cases=["S01"], variants=["fixed"])
    fingerprint = {"active": "original"}
    monkeypatch.setattr(matrix, "_source", lambda: dict(fingerprint))
    monkeypatch.setattr(matrix, "_inputs", lambda *_: dict(shared="same", sensors={"rgbd": "depth"}))

    def capture(path, *_):
        path.mkdir()
        if stage == "capture":
            fingerprint["active"] = "edited"

    def replay(source, path, *_, lidar_voxel_m, refine_wrist, refine_lidar):
        assert not refine_wrist and not refine_lidar
        path.mkdir()
        _write(path / "cell.json", dict(variant="fixed", shared_sha256="same", sensor_digest="depth"))
        if stage == "replay":
            fingerprint["active"] = "edited"

    def score(source, results, variants, rules, path, *, lidar_voxel_m):
        path.mkdir()
        _write(path / "scores.json", dict(layout="practice", case="S01", seed=1901,
                                          variants={"fixed": dict(gate=dict(status="pass"))}))
        fingerprint["active"] = "edited"

    monkeypatch.setattr(matrix, "_capture", capture)
    monkeypatch.setattr(matrix, "_replay", replay)
    monkeypatch.setattr(matrix, "score_case", score)
    if stage in ("replay", "score"):
        assert matrix.run(root, "capture", **options) == 0
    if stage == "score":
        assert matrix.run(root, "replay", resume=True, **options) == 0
    with pytest.raises(ValueError, match="source changed"):
        matrix.run(root, stage, resume=stage in ("replay", "score"), **options)
    assert not (root / "summary.json").exists()
    fingerprint["active"] = "original"
    with pytest.raises(ValueError, match="source changed"):
        matrix.run(root, "all", resume=True, **options)


def test_resume_cannot_reuse_scores_from_a_different_replay(tmp_path, monkeypatch):
    rules = matrix.verify._json(matrix.RULES)
    rules["cases"]["S01"] = 3
    monkeypatch.setattr(matrix, "RULES", tmp_path / "toy-rules.json")
    _write(matrix.RULES, rules)
    root, existing = tmp_path / "trial", tmp_path / "practice"
    _packets(existing / "S01")
    options = dict(cases=["S01"], variants=["fixed"], captures=existing)
    assert matrix.run(root, "all", **options) == 0
    replay = root / "results/S01/fixed"
    receipt = matrix.verify._json(replay / "receipt.json")
    upstream = matrix.verify._json(root / "scores/S01/receipt.json")["dependencies"]
    assert upstream["inputs"] == matrix.verify._digest(root / "inputs.json")
    assert upstream["matrix"] == matrix.verify._digest(root / "matrix.json")
    assert upstream["replays"] == {"fixed": matrix.verify._digest(replay / "receipt.json")}
    # A coherent replacement of the replay and its own receipt must still
    # invalidate the previously published score, including timing fields.
    cell = matrix.verify._json(replay / "cell.json")
    _write(replay / "cell.json", dict(cell, total_s=cell["total_s"] + 1))
    receipt["files"]["cell.json"] = matrix.verify._digest(replay / "cell.json")
    _write(replay / "receipt.json", receipt)
    for stage in ("replay", "score", "all"):
        with pytest.raises(ValueError, match="changed evidence.*scores/S01"):
            matrix.run(root, stage, resume=True, **options)
