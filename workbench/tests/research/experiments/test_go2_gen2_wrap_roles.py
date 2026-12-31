"""Public D100 role binding with synthetic checkpoints, independent of generated files."""
from copy import deepcopy
import importlib.util
from pathlib import Path

import numpy as np
import pytest

from workbench.research.experiments import go2_gen2_wrap_roles as roles
from workbench.research.experiments.go2_gen2_actor import SHAPE, save
from workbench.research.experiments.go2_gen2_surface_roles import KEYS


def test_frozen_public_rows_and_actors():
    assert tuple(roles.WEIGHTS) == ("dr226101", "dr226102")
    assert roles._digest(roles.WEIGHTS) == "1acde99f287da2ff13994d753fd1b75adde97e28a4557756c4636401436c1a35"
    assert roles._digest(list(roles.ROWS.values())) == "396c43d68a6bdea588c8814e02bdfe45c7f029d58c54a0944b67718c79ba698b"
    assert roles.BATCHES == {
        "base": tuple("surface3-carry-3-"+key for key in KEYS),
        "novel": tuple("surface3-carry-3-2703892-"+key for key in KEYS),
    }


@pytest.fixture
def inputs(tmp_path, monkeypatch):
    rows = []
    for name in roles.ROWS:
        row = dict(name=name, key=name.rsplit("-", 1)[1], n=500, split="surface_transport",
                   gen2_stage_two=True, gen2_stage_three=True, analysis_only=True, promote=False,
                   gen2_carry={"expected": {"mode": "H", "payload": {"mass_kg": 1.}}},
                   gen2_probe={"q": [[0., 1., 2., 3.]]}, gen2_surface={"before": .7})
        monkeypatch.setitem(roles.ROWS, name, roles._digest(row))
        rows.append(row)
    paths = {}
    for i, tag in enumerate(roles.WEIGHTS):
        paths[tag] = tmp_path/(tag+"-v10.npz")
        pin = save(paths[tag], np.full(SHAPE, float(i)), np.zeros(SHAPE), 10)
        monkeypatch.setitem(roles.WEIGHTS, tag, pin)
    return rows, paths


@pytest.mark.parametrize("batch,start", [("base", 0), ("novel", 8)])
def test_actor_order_and_exact_roundtrip(inputs, batch, start):
    rows, weights = inputs
    originals = deepcopy(rows)
    panel = roles.expand(rows, dict(reversed(list(weights.items()))), batch=batch)
    assert len(panel) == 16 and rows == originals
    assert [c["gen2_screen"] for c in panel] == ["dr226101", "dr226102"] * 8
    roles.check_panel(panel, batch=batch)
    roles.check_panel([dict(c, boot=True) for c in panel])
    for i, c in enumerate(panel):
        raw = originals[start+i//2]
        tag = c["gen2_screen"]
        assert roles.check_role(dict(c, boot=True), tag) == raw
        assert c == dict(raw, name=tag+"-"+raw["name"], gen2_screen=tag,
                         robust=dict(mode="gen2", sha256=roles.WEIGHTS[tag], path=str(weights[tag])))
    panel[0]["gen2_carry"]["expected"]["payload"]["mass_kg"] = .5
    assert rows == originals and panel[0]["gen2_carry"] != panel[1]["gen2_carry"]
    with pytest.raises(ValueError):
        roles.check_panel(panel)


def test_input_pins_apply_to_both_halves(inputs):
    rows, weights = inputs
    for bad in (rows[:8], rows[::-1], rows[:8]*2, [None, *rows[1:]],
                [*rows[:-1], dict(rows[-1], gen2_surface={"before": .71})]):
        with pytest.raises(ValueError):
            roles.expand(bad, weights)
    for bad in ({}, dict(weights, nom226101=weights["dr226101"]),
                dict(weights, dr226101=weights["dr226102"])):
        with pytest.raises(ValueError):
            roles.expand(rows, bad)
    with pytest.raises(ValueError):
        roles.expand(*inputs, batch="all")


def test_no_mixed_reordered_or_partial_panel(inputs):
    base = roles.expand(*inputs)
    novel = roles.expand(*inputs, batch="novel")
    for bad in ([], novel[:-2], base+novel, base[::-1], base[2:]+base[:2],
                base[:8]+novel[8:], base[:8]*2, [None, *base[1:]],
                [dict(base[0], boot=True), *base[1:]]):
        with pytest.raises(ValueError):
            roles.check_panel(bad)
    with pytest.raises(ValueError):
        roles.check_panel(novel, batch="base")


@pytest.mark.parametrize("change", [
    {"boot": 1}, {"boot": False}, {"name": "wrong"}, {"gen2_screen": "dr226102"},
    {"n": 500.}, {"gen2_stage_three": False}, {"seed": 1}, {"promote": True},
    {"train_block": 1}, {"ablate": "off"}, {"gen2_probe": {"q": [[0., 1., 2., 4.]]}},
])
def test_reject_scene_changes(inputs, change):
    row = roles.expand(*inputs)[0]
    with pytest.raises(ValueError):
        roles.check_role(dict(row, **change), "dr226101")


def test_reject_stochastic_or_substituted_actor(inputs, tmp_path, monkeypatch):
    panel = roles.expand(*inputs)
    tag = "dr226101"
    for change in ({"sigma": 0.}, {"mode": "other"}, {"path": None}, {"sha256": "0"*64}):
        changed = dict(panel[0], robust=dict(panel[0]["robust"], **change))
        with pytest.raises(ValueError):
            roles.check_role(changed, tag)
    path = inputs[1][tag]
    copy = tmp_path/"other"/path.name
    copy.parent.mkdir()
    copy.write_bytes(path.read_bytes())
    panel[2]["robust"]["path"] = str(copy)
    with pytest.raises(ValueError):
        roles.check_panel(panel)
    path.write_bytes(b"changed")
    with pytest.raises(ValueError):
        roles.check_role(panel[0], tag)
    old = tmp_path/"old"/path.name
    old.parent.mkdir()
    pin = save(old, np.zeros(SHAPE), np.zeros(SHAPE), 9)
    monkeypatch.setitem(roles.WEIGHTS, tag, pin)
    with pytest.raises(ValueError):
        roles.expand(inputs[0], dict(inputs[1], dr226101=old))


def test_isolated_worker_import(inputs, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(roles.__file__).parent))
    spec = importlib.util.spec_from_file_location("go2_gen2_wrap_roles", roles.__file__)
    worker = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(worker)
    monkeypatch.setattr(worker, "WEIGHTS", roles.WEIGHTS)
    monkeypatch.setattr(worker, "ROWS", roles.ROWS)
    panel = worker.expand(*inputs, batch="novel")
    worker.check_panel(panel)
    assert worker.check_role(dict(panel[0], boot=True), "dr226101") == inputs[0][8]
