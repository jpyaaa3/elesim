"""Exercise explicit collision retries on the tiny three-sheet Sim recording."""
from hashlib import sha256
import json
from math import nextafter
from shutil import copytree

import pytest

from elesim_pilot.slam import export
from elesim_protocol.environment_artifact import EnvironmentArtifact
from workbench.research.experiments.slam import vent_live_pair, vent_retry
from workbench.tests.research.experiments.test_slam_vent_live_pair import DATA, _session


@pytest.fixture(scope="module")
def original(tmp_path_factory):
    root = tmp_path_factory.mktemp("synthetic-retry")
    session, pair = root/"session", root/"pair"
    meta = _session(session)
    (session/"stress.json").write_text(json.dumps(
        dict(synthetic=True, digest=meta["sha256"], parent="f"*64)))
    # Generate a real Pilot proposal without manufacturing 65 disconnected sheets.
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(export, "MAX_COLLISION_SHELLS", 2)
        vent_live_pair.stress_pair(session, pair, DATA)
        yield pair, session/"sensors"


@pytest.mark.parametrize("wrist_gaps", [False, True])
def test_retry_keeps_paired_collision_and_provenance(original, tmp_path, wrist_gaps):
    pair, sensors = original
    raw = (pair/"comparison.json").read_bytes()
    source = json.loads(raw)
    out = tmp_path/"retry"
    result = vent_retry.run(pair, sensors, out, wrist_gaps=wrist_gaps)
    assert result.get("wrist_gaps", False) is wrist_gaps
    assert (pair/"comparison.json").read_bytes() == raw
    assert json.loads((out/"comparison.json").read_text()) == result
    assert result["retry"]["parent"] == sha256(raw).hexdigest()
    assert result["blind"]["collision_sha256"] == result["full"]["collision_sha256"]
    assert result["blind"]["collision_sha256"] != source["blind"]["collision_sha256"]
    assert not result["inspection"]["collision"] and not result["blind"]["baked_seq"]
    for side in ("blind", "full"):
        before = json.loads((pair/side/"environment/report.json").read_text())
        after = json.loads((out/side/"environment/report.json").read_text())
        assert result["retry"]["proposal"] == before["patches"]["retry"]
        assert result["retry"]["revisions"][side] == before["revision"]
        assert after["patches"]["kept_patches"] == 2
        assert after["input_sha256"] == before["input_sha256"]
        artifact = EnvironmentArtifact.load(out/result[side]["scene"])
        assert artifact.revision == result[side]["revision"]
    with pytest.raises(ValueError, match="original stress pair"):
        vent_retry.run(out, sensors, tmp_path/"again")
    with pytest.raises(ValueError, match="separate output"):
        vent_retry.run(pair, sensors, pair/"nested")


def test_retry_rejects_different_proposals_and_changed_replay(original, tmp_path):
    source, sensors = original
    pair = copytree(source, tmp_path/"pair")
    path = pair/"blind/environment/report.json"
    raw = path.read_bytes()
    report = json.loads(raw)
    report["patches"]["retry"]["min_area_m2"] += .001
    path.write_text(json.dumps(report))
    with pytest.raises(ValueError, match="different or infeasible"):
        vent_retry.run(pair, sensors, tmp_path/"mismatch")
    assert not (tmp_path/"mismatch").exists()
    path.write_bytes(raw)
    with (pair/"full/map/report.json").open("ab") as stream:
        stream.write(b" ")
    with pytest.raises(ValueError, match="replay changed"):
        vent_retry.run(pair, sensors, tmp_path/"modified")
    assert not (tmp_path/"modified/comparison.json").exists()


def test_retry_checks_sensor_lineage_and_recomputes_matching_proposals(original, tmp_path):
    source, sensors = original
    pair = copytree(source, tmp_path/"pair")
    path = pair/"comparison.json"
    raw = path.read_bytes()
    for key in ("digest", "parent"):
        summary = json.loads(raw)
        summary["stress"][key] = "0"*64 if key == "digest" else summary["original"]
        path.write_text(json.dumps(summary))
        with pytest.raises(ValueError, match="original stress pair"):
            vent_retry.run(pair, sensors, tmp_path/key)
        assert not (tmp_path/key).exists()
    path.write_bytes(raw)
    # One representable step changes neither retained count nor omitted area.
    # Checking the two sides against each other alone cannot detect this edit.
    for side in ("blind", "full"):
        path = pair/side/"environment/report.json"
        report = json.loads(path.read_bytes())
        retry = report["patches"]["retry"]
        retry["min_area_m2"] = nextafter(retry["min_area_m2"], 0.)
        path.write_text(json.dumps(report))
    with pytest.raises(ValueError, match="collision proposal differs from original replay"):
        vent_retry.run(pair, sensors, tmp_path/"tampered")
    assert not (tmp_path/"tampered/comparison.json").exists()


def test_scene_checks_exact_map_and_recomputed_patch_statistics(original, tmp_path):
    pair, _ = original
    root = pair/"blind"
    copytree(root/"map", tmp_path/"map")
    report = json.loads((root/"environment/report.json").read_text())
    for field, message in (("hash", "map changed"), ("area", "surface differs")):
        proposal = json.loads((root/"environment/report.json").read_text())
        if field == "hash":
            proposal["input_sha256"]["rays.npz"] = "0"*64
        else:
            proposal["patches"]["retry"]["omitted_area_m2"] += .001
        with pytest.raises(ValueError, match=message):
            vent_live_pair._scene(root/"sensors", tmp_path, report["surface_voxel_m"],
                                  inspection=False, proposal=proposal)
        assert not (tmp_path/"environment").exists()
