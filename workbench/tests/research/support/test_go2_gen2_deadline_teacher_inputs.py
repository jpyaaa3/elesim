"""Teacher input clocks and separation, without running or selecting controllers."""
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def inputs(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[4]/"payload/runtime/docker/sim/app"))
    from workbench.research.support import go2_gen2_deadline_teacher_inputs
    return go2_gen2_deadline_teacher_inputs


def test_expansion_only_extends_the_projection(inputs):
    arm = np.zeros((607, 4))
    arm[200:480, 0] = .05
    row = dict(key="WQ", n=560, split="screen", tail=300, deadline_trial={},
               switch=[[180, [0., 0., 0.]], [400, [0., .35, -.8]]],
               gen2_brake_sweep={"start": 166}, gen2_probe={"q": arm[166:].tolist()})
    canonical = dict(key="WQ", n=607, switch=[*row["switch"], [560, [0., 0., 0.]]],
                     gen2_probe={"q": arm.tolist()})
    row["scene"] = inputs.train.physical_id(canonical)
    before = deepcopy(row)
    check = inputs._projection(row, arm)
    assert row == before and check["n"] == 607 and check["switch"] == canonical["switch"]
    assert "gen2_brake_sweep" not in check and "deadline_trial" not in check
    assert inputs.train.family(row) != inputs.train.family(check)
    assert np.array_equal(inputs.commanded(check, 860), inputs.commanded(row, 860))
    arm[595, 0] += .001
    with pytest.raises(ValueError, match="expanded physical identity"):
        inputs._projection(row, arm)


def prototypes(inputs):
    rows = [dict(key="WQ", split="train", n=100,
                 gen2_surface=dict(before=.8, after=.8, normal=[1., 0.], offset_m=0.),
                 switch=[[50, inputs.velocity(k).tolist()]])
            for k in ("WQ", "WE", "SQ", "SE", "AQ", "AE", "DQ", "DE")]
    records = [dict(projected_family=inputs.train.family(row), family=f"actual-{i}")
               for i, row in enumerate(rows)]
    return rows, records


@pytest.mark.parametrize("collision", ["family", "projected_family", "scene", "cross", "within"])
def test_both_families_and_the_actual_scene_are_excluded(inputs, collision):
    rows, records = prototypes(inputs)
    scenes, families = set(), set()
    if collision == "scene":
        scenes.add(inputs.train.physical_id(rows[2]))
    elif collision == "cross":
        records[3]["family"] = records[4]["projected_family"]
    elif collision == "within":
        records[4]["family"] = records[2]["family"]
    else:
        families.add(records[3][collision])
    inv = inputs.exclusions.Inventory(frozenset(scenes), frozenset(families), 0)
    with pytest.raises(ValueError, match="repeated"):
        inputs._check(records, rows, inv)


def test_tampered_parent_is_rejected_before_loading_carriers(inputs, tmp_path):
    folder = tmp_path/"v2-frozen1206"
    folder.mkdir()
    (folder/"inputs.json").write_text("{}")
    with pytest.raises(ValueError, match="changed input"):
        inputs.prepare(tmp_path)
    assert list(tmp_path.iterdir()) == [folder]


@pytest.fixture
def base():
    folder = Path(__file__).resolve().parents[3]/"evidence/generated/go2-gen2-1222g1/inc235/bound320"
    if not (folder/"v2-frozen1206/inputs.json").is_file():
        pytest.skip("archived public training sources unavailable")
    return folder


def test_real_training_draw_matches_public_v10_carriers_and_two_stop_clocks(inputs, base):
    rows, info = inputs.prepare(base)
    assert len(rows) == info["scenes"] == info["families"] == 8
    assert info["training_only"] and info["input_only"] and not info["full_separation_proven"]
    assert not any(info[k] for k in ("train", "execute", "promote", "sealed"))
    assert info["legacy_without_family"] == 1480 and "미입증" in inputs.report(info)
    assert info["sha256"] == inputs.PLAN == inputs.digest({k:v for k,v in info.items() if k != "sha256"})
    assert len({r["family"] for r in info["records"]}) == 8
    assert len({r["scene"] for r in info["records"]}) == 8
    assert len({r["model"] for r in info["records"]}) == 2
    assert len({r["arm_sha256"] for r in info["records"]}) == 4
    assert len({r["command_sha256"] for r in info["records"]}) == 4
    assert "robot_xml" not in json.dumps(info) and "gen2_probe" not in json.dumps(info)
    for row, item in zip(rows, info["records"], strict=True):
        assert inputs.digest(row) == item["d2_sha256"]
        assert row["n"] == 560 and row["tail"] == 300 and not {"robust","train_block","boot"} & row.keys()
        assert row["deadline_trial"]["training_only"] and not row["deadline_trial"]["execute"]
        assert inputs.restart_clock(row) == (180, 400, 560)
        assert (item["first"],item["second"]) in inputs.DRIVES
        assert inputs.ledger._identity(row) == item["scene"]
        assert inputs.train.family(row) == item["family"]
        donor = inputs.frozen.original(row)
        assert inputs.digest(donor) == item["donor"]
        target = inputs.frozen._targets(donor)
        q = np.vstack((target, np.tile(target[-1], (860-len(target), 1))))
        assert sha256(q.astype("<f8").tobytes()).hexdigest() == item["arm_sha256"]
        assert (item["mode"],item["kg"]) in (("G",.5), ("H",1.))
        assert (item["mode"] == "G") == (len(target) > 560) == (item["family"] != item["projected_family"])
        command = np.zeros((860, 3), dtype="<f8")
        for k, value in item["clock"]:
            command[k:] = value
        assert [k for k,_ in item["clock"]] == [0,180,400,560]
        assert np.array_equal(command, inputs.commanded(row,860)[:860])
        assert sha256(command.tobytes()).hexdigest() == item["command_sha256"]


def test_change_to_sign_or_order_cannot_reuse_the_draw_pin(inputs, base, monkeypatch):
    monkeypatch.setattr(inputs, "DRIVES", inputs.DRIVES[::-1])
    with pytest.raises(ValueError, match="different teacher prototype"):
        inputs.fingerprints(base)
