"""SLAM benchmark scope, evidence and sensor/evaluator separation."""
import json

import pytest

from workbench.tools.bench.catalog import ROOT, build, source_closure
from workbench.tools.bench.runner import assess, exit_code, report, run, verify


DATA = {"data": str(ROOT / "payload/data")}


@pytest.mark.parametrize("param", [
    {"count": 2}, {"count": 5001}, {"count": 3.5}, {"seed": -1}, {"noise": "true"},
    {"case": "S99"}, {"mode": "invalid"}, {"unknown": True},
    {"imu": 1}, {"initial_tilt_deg": [0, 2]}, {"case": "S05", "initial_tilt_deg": [0]},
    {"case": "S05", "initial_tilt_deg": [1., float("nan")]},
    {"case": "S05", "initial_tilt_deg": [1., False]},
])
def test_room_plan_rejects_unavailable_inputs(param):
    with pytest.raises(ValueError):
        build("slam-room", DATA, param)


def test_only_evaluator_reads_private_truth():
    plan = build("slam-room", DATA, {"noise": True, "case": "S06", "mode": "stereo"})
    generate, track, evaluate = plan.stages
    assert "--noise" in generate.args and "S06" in generate.args
    assert track.inputs == ("data",) and track.reads == ("capture/room/sensors",)
    assert "stereo" in track.args and "S06" not in track.args
    assert "capture/room/evaluation" in evaluate.reads and evaluate.phase == "evaluate"
    files = {p.name for p in source_closure(track.module, "workbench.research.support.worker")}
    assert "replay.py" in files
    assert not files.intersection({"generate.py", "room.py", "slam_score.py"})
    repeat = build("slam-replay", {**DATA, "sensors": "sensors", "truth": "truth"})
    track, evaluate = repeat.stages
    assert track.inputs == ("data", "sensors") and not track.reads
    assert evaluate.inputs == ("truth",)
    assert not plan.scope["hardware"] and not plan.scope["physics"]


def test_only_generator_receives_initial_tilt_and_imu_model(tmp_path):
    plan = build("slam-room", DATA, {"case": "S05", "count": 3, "imu": True,
                                    "initial_tilt_deg": [-3, 7]})
    generate, track, evaluate = plan.stages
    assert generate.args[-4:] == ("--initial-tilt-deg", "-3", "7", "--imu")
    for stage in (track, evaluate):
        assert "--initial-tilt-deg" not in stage.args and "--imu" not in stage.args
    for path in ("capture/room/evaluation", "predictions/run", "evaluation"):
        (tmp_path / path).mkdir(parents=True)
    (tmp_path / "predictions/run/report.json").write_text(json.dumps(
        dict(mode="rgbd", frames=3, tracked=3, points=4, sensor_digest="b"*64)))
    (tmp_path / plan.result).write_text(json.dumps(
        dict(schema_version=1, frames=3, tracked=3, max_gap_frames=0, coverage=1., surface={"points": 4})))
    manifest = tmp_path / "capture/room/evaluation/parameters.json"
    params = dict(case="S05", count=3, seed=17, noise=False, sensors="b"*64)
    manifest.write_text(json.dumps(params))
    with pytest.raises(ValueError, match="unexpected SLAM room"):
        assess(plan.document(), tmp_path)
    manifest.write_text(json.dumps(dict(params, initial_tilt_deg=[-3., 7.], imu=True)))
    assert assess(plan.document(), tmp_path)["accepted"]


def test_tracking_loss_is_complete_but_does_not_pass_coverage_gate(tmp_path):
    plan = build("slam-replay", {**DATA, "sensors": "sensors", "truth": "truth"})
    predictions = tmp_path / "predictions/run"
    predictions.mkdir(parents=True)
    (tmp_path / "evaluation").mkdir()
    record = dict(mode="rgbd", sensor_digest="a"*64, tracked=4, frames=5, points=30)
    (predictions / "report.json").write_text(json.dumps(record))
    result = dict(schema_version=1, frames=5, tracked=4, max_gap_frames=1, coverage=.8,
                  surface={"points": 30})
    (tmp_path / plan.result).write_text(json.dumps(result))
    decision = assess(plan.document(), tmp_path)
    assert exit_code(decision) == 1 and decision["quality_acceptance"] == "pending"
    result["coverage"] = 1
    (tmp_path / plan.result).write_text(json.dumps(result))
    with pytest.raises(ValueError, match="inconsistent"):
        assess(plan.document(), tmp_path)


def test_generate_track_score_then_replay_the_same_recording(tmp_path):
    plan = build("slam-room", DATA, {"count": 3, "case": "S01", "mode": "rgbd"})
    first = tmp_path / "first"
    manifest = run(plan, first)
    assert exit_code(manifest) == 0, manifest.get("error")
    result = verify(first)["decision"]
    assert result["quality_acceptance"] == "pending"
    assert result["result"]["coverage"] == 1.
    assert result["result"]["body"]["rpe_pairs"] == 2
    assert "ate_rmse_m" in report(first)

    room = first / "work/capture/room"
    inputs = dict(DATA, sensors=str(room / "sensors"), truth=str(room / "evaluation"))
    repeat = build("slam-replay", inputs, {"mode": "lidar"})
    second = tmp_path / "second"
    manifest = run(repeat, second)
    assert exit_code(manifest) == 0, manifest.get("error")
    assert verify(second)["decision"]["sensor_digest"] == result["sensor_digest"]
    assert [s["name"] for s in manifest["stages"]] == ["track", "evaluate"]
    manifest["decision"]["result"]["coverage"] = 0
    (second / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="metrics differ"):
        verify(second)

    other_truth = tmp_path / "unrelated"
    other_truth.mkdir()
    (other_truth / "parameters.json").write_text(json.dumps({"count": 3, "sensors": "0"*64}))
    invalid = build("slam-replay", {**inputs, "truth": str(other_truth)})
    manifest = run(invalid, tmp_path / "rejected")
    assert exit_code(manifest) == 2 and not manifest["stages"]
    assert "different recordings" in manifest["error"]
