"""Synthetic teacher proposals. Never read or create independent evaluation inputs."""
from hashlib import sha256
import json
from pathlib import Path

import pytest


@pytest.fixture
def teacher(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[4]/"payload/runtime/docker/sim/app"))
    from workbench.research.analysis import go2_gen2_deadline_teacher_exclusions
    return go2_gen2_deadline_teacher_exclusions


def row(key="WQ", **changes):
    return dict(split="train", n=40, key=key, tail=300) | changes


def ids(case):
    from workbench.research.support import go2_gen2_deadline_training as train
    return train.physical_id(case), train.family(case)


def test_mirrors_are_same_scene_even_if_renamed(teacher):
    a, b = row(), row("WE", name="renamed", seed=99, path="A", tail=360)
    scene, family = ids(a)
    assert ids(b) == (scene, family)
    with pytest.raises(ValueError, match="repeated scene"):
        teacher.Inventory(frozenset({scene}), frozenset(), 1).check([b])


def test_same_family_with_shifted_clock_or_mirrored_turn(teacher):
    a = row(switch=[[17, [0., .35, -.8]]])
    b = row("WE", switch=[[19, [0., -.35, .8]]], n=42)
    assert ids(a)[0] != ids(b)[0] and ids(a)[1] == ids(b)[1]
    with pytest.raises(ValueError, match="repeated family"):
        teacher.Inventory(frozenset(), frozenset({ids(a)[1]}), 0).check([b])


@pytest.mark.parametrize("rows", [
    [], [row(split="screen")], [row(deadline_trial={})], [row(scene="0"*64)],
    [row(family="0"*64)], [row(), row("WE")], [row(), row(n=48)],
])
def test_non_training_spoofs_and_duplicate_prototypes_are_rejected(teacher, rows):
    with pytest.raises(ValueError):
        teacher.Inventory(frozenset(), frozenset(), 0).check(rows)


def test_union_keeps_unknown_legacy_ids_and_excludes_old_aliases(teacher, tmp_path, monkeypatch):
    prior, alias, latest, old = map(row, ("WQ", "AQ", "SQ", "DQ"))
    denied = frozenset([ids(old)[0], ids(latest)[0]])
    control = teacher.train.inventory([prior])
    ledger = {"selection": teacher.train.inventory([latest, row("AQ", n=45)])}
    monkeypatch.setattr(teacher, "_public", lambda base: (ledger, [ids(alias)[0]]))
    monkeypatch.setattr(teacher, "_history", lambda base: (denied, control))
    data = teacher.inventory(tmp_path)
    assert len(data.scenes) == 5 and data.legacy_without_family == 1
    for case in (prior, alias, latest, old):
        with pytest.raises(ValueError, match="repeated scene"):
            data.check([case])
    proposal = row("WQ", switch=[[20, [0., 0., 0.]], [26, [-.8, 0., .8]]])
    result = teacher.check_candidates(tmp_path, [proposal])
    assert result == dict(training_only=True, promote=False, scenes=1, families=1,
                          legacy_without_family=1, full_separation_proven=False)
    text = teacher.report(tmp_path)
    assert "미입증" in text and ids(old)[0] not in text
    assert not list(tmp_path.iterdir())


def test_history_checks_each_plan_against_prior_manifest(teacher, tmp_path, monkeypatch):
    def store(name, data):
        path = tmp_path/name
        path.parent.mkdir(exist_ok=True)
        raw = data if isinstance(data, bytes) else json.dumps(data).encode()
        path.write_bytes(raw)
        return sha256(raw).hexdigest()

    case = row(branch="dr226101")
    case["scene"] = ids(case)[0]
    prior = store("v2-drill778/excluded.json", ["a"*64])
    plan = store("v2-drill778/dr226101.json", [case, case])
    proof = f"{prior}  plans/excluded.json\n{plan}  plans/dr226101.json\n".encode()
    monkeypatch.setattr(teacher, "DRILL", store("v2-drill779/inputs.sha256", proof))
    registration = dict(prior=prior, training_only=True, promote=False,
                        scenes={"dr226101":[case["scene"]]})
    monkeypatch.setattr(teacher, "TRAINING", store("v2-brake780/registered.json", registration))
    assert teacher._history(tmp_path) == (frozenset({"a"*64}), teacher.train.inventory([case]))
    store("v2-drill778/dr226101.json", [case])
    with pytest.raises(ValueError, match="changed input"):
        teacher._history(tmp_path)


def test_unsigned_public_copy_is_rejected(teacher, tmp_path):
    target = tmp_path/"v2-qualification1182/qualification.json"
    target.parent.mkdir()
    target.write_text("{}")
    with pytest.raises(ValueError, match="changed input"):
        teacher.inventory(tmp_path)
