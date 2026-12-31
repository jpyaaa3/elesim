"""Frozen, ordered phase790 role binding without a generated-data dependency."""
from copy import deepcopy
import importlib.util
from pathlib import Path

import numpy as np
import pytest

from workbench.research.experiments import go2_gen2_phase_roles as roles
from workbench.research.experiments.go2_gen2_actor import SHAPE, save


def test_original_registration_and_only_two_dr_actors():
    assert tuple(roles.WEIGHTS) == ("dr226101", "dr226102")
    assert roles._digest(roles.WEIGHTS) == "1acde99f287da2ff13994d753fd1b75adde97e28a4557756c4636401436c1a35"
    assert roles._digest(list(roles.ROWS.values())) == "73b7e5d01d4d69d936c700d83fc70325ff36e32b2084b9ee5fc686cb2db5394e"
    assert set(roles.BATCHES["overlap"]).isdisjoint(roles.BATCHES["control"])
    assert set(roles.BATCHES["overlap"]+roles.BATCHES["control"]) == set(roles.ROWS)


@pytest.fixture
def inputs(tmp_path, monkeypatch):
    rows = []
    for seed, key in roles.ROWS:
        row = dict(name=f"train3-carry-G-{seed}-0-{key}", key=key, seed=seed, n=514,
                   split="train", gen2_stage_two=True, gen2_grip_sweep=True,
                   gen2_probe={"q": [[1., 2., 3., 4.]]}, gen2_surface={"before": .7})
        if (seed, key) in roles.BATCHES["overlap"]:
            row["gen2_brake_sweep"] = dict(profile="phase790", post_ticks=100)
        monkeypatch.setitem(roles.ROWS, (seed, key), roles._digest(row))
        rows.append(row)
    paths = {}
    for i, tag in enumerate(roles.WEIGHTS):
        paths[tag] = tmp_path/(tag+"-v10.npz")
        pin = save(paths[tag], np.full(SHAPE, float(i)), np.zeros(SHAPE), 10)
        monkeypatch.setitem(roles.WEIGHTS, tag, pin)
    return rows, paths


@pytest.mark.parametrize("batch,keys", [("overlap", "AQ SE WQ DE WE DQ SQ AE"),
                                        ("control", "WE DQ AE SQ AQ SE WQ DE"), ("wq", "WQ")])
def test_expansion_preserves_every_physical_field(inputs, batch, keys):
    rows, paths = inputs
    original = deepcopy(rows)
    panel = roles.expand(rows, dict(reversed(list(paths.items()))), batch=batch)
    assert rows == original
    assert [r["key"] for r in panel[::2]] == keys.split()
    assert [r["gen2_screen"] for r in panel] == list(paths)*len(keys.split())
    roles.check_panel(panel, batch=batch)
    roles.check_panel([dict(r, boot=True) for r in panel])
    for c in panel:
        tag = c["gen2_screen"]
        raw = roles.check_role(dict(c, boot=True), tag)
        assert raw in original
        assert c == dict(raw, name=tag+"-"+raw["name"], gen2_screen=tag,
                         robust=dict(mode="gen2", sha256=roles.WEIGHTS[tag], path=str(paths[tag])))
        assert ("gen2_brake_sweep" in c) is (batch != "control")
    panel[0]["gen2_probe"]["q"][0][0] += 1.
    assert rows == original and panel[0]["gen2_probe"] != panel[1]["gen2_probe"]
    with pytest.raises(ValueError):
        roles.check_panel(panel)


def test_only_precommitted_source_order_and_weights(inputs):
    rows, paths = inputs
    for invalid in (rows[:-1], rows[::-1], rows[1:]+rows[:1], rows[:8]*2,
                    [dict(rows[0], train_block=1), *rows[1:]], [None, *rows[1:]]):
        with pytest.raises(ValueError):
            roles.expand(invalid, paths, batch="wq")
    for invalid in ({}, dict(paths, nom226101=paths["dr226101"]), dict(paths, dr226101=paths["dr226102"])):
        with pytest.raises(ValueError):
            roles.expand(rows, invalid)
    with pytest.raises(ValueError):
        roles.expand(rows, paths, batch="all")


def test_no_mixed_or_partial_panels(inputs):
    early = roles.expand(*inputs, batch="control")
    late = roles.expand(*inputs, batch="overlap")
    probe = roles.expand(*inputs, batch="wq")
    for trial in ([], early+late, early[:2], late[:-2], late[::-1], late[2:]+late[:2],
                  [late[0], late[0]], [late[0], None], early[:8]+late[8:],
                  [dict(probe[0], boot=True), probe[1]], probe[::-1], [early[12], early[13]]):
        with pytest.raises(ValueError):
            roles.check_panel(trial)
    for wrong in ("overlap", "control", "all"):
        with pytest.raises(ValueError):
            roles.check_panel(probe, batch=wrong)


@pytest.mark.parametrize("change", [
    {"boot": 1}, {"boot": False}, {"name": "wrong"}, {"gen2_screen": "dr226102"},
    {"n": 515}, {"n": 514.}, {"split": "dev"}, {"gen2_stage_two": False}, {"promote": False},
    {"train_block": 1}, {"training_limit": 500}, {"ablate": "off"}, {"analysis_only": True},
    {"gen2_brake_sweep": {"profile": "phase790", "post_ticks": 101}}, {"gen2_surface": {"before": .8}},
])
def test_single_row_rejects_unregistered_mutations(inputs, change):
    row = roles.expand(*inputs, batch="wq")[0]
    with pytest.raises(ValueError):
        roles.check_role(dict(row, **change), "dr226101")


@pytest.mark.parametrize("change", [
    {"mode": "context"}, {"sigma": 0.}, {"noise": 7}, {"sign": 1}, {"brake_only": True},
    {"path": "dr226101-v10.npz"}, {"sha256": "0"*64}, {"path": None},
])
def test_actor_is_deterministic_and_bound(inputs, change):
    row = roles.expand(*inputs, batch="wq")[0]
    row["robust"].update(change)
    with pytest.raises(ValueError):
        roles.check_role(row, "dr226101")


def test_replay_rechecks_file_bytes_and_update_number(inputs, monkeypatch, tmp_path):
    panel = roles.expand(*inputs)
    tag = "dr226101"
    path = inputs[1][tag]
    duplicate = tmp_path/"copied"/path.name
    duplicate.parent.mkdir()
    duplicate.write_bytes(path.read_bytes())
    panel[2]["robust"]["path"] = str(duplicate)
    with pytest.raises(ValueError):
        roles.check_panel(panel)
    path.write_bytes(b"changed")
    with pytest.raises(ValueError):
        roles.check_role(panel[0], tag)
    earlier = tmp_path/"old"/path.name
    earlier.parent.mkdir()
    pin = save(earlier, np.zeros(SHAPE), np.zeros(SHAPE), 9)
    monkeypatch.setitem(roles.WEIGHTS, tag, pin)
    with pytest.raises(ValueError):
        roles.expand(inputs[0], dict(inputs[1], dr226101=earlier))


def test_worker_import_outside_package(inputs, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(roles.__file__).parent))
    spec = importlib.util.spec_from_file_location("go2_gen2_phase_roles", roles.__file__)
    worker = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(worker)
    monkeypatch.setattr(worker, "WEIGHTS", roles.WEIGHTS)
    monkeypatch.setattr(worker, "ROWS", roles.ROWS)
    panel = worker.expand(*inputs, batch="wq")
    worker.check_panel(panel)
    assert worker.check_role(dict(panel[0], boot=True), "dr226101") == inputs[0][4]
