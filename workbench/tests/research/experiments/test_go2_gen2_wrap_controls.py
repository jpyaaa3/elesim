"""Check matched control scenes and checkpoint bindings without a physics run."""
from copy import deepcopy
import importlib.util
from pathlib import Path

import numpy as np
import pytest

from workbench.research.experiments import go2_gen2_phase_controls as phase
from workbench.research.experiments import go2_gen2_wrap_controls as controls
from workbench.research.experiments import go2_gen2_wrap_worker as worker
from workbench.research.experiments.go2_gen2_actor import SHAPE, save
from workbench.research.experiments.go2_gen2_surface_roles import _digest


@pytest.fixture
def inputs(tmp_path, monkeypatch):
    public = []
    for name in controls.ROWS:
        row = dict(name=name, key=name.rsplit("-", 1)[1], n=500, split="surface_transport",
                   gen2_stage_two=True, gen2_stage_three=True, analysis_only=True, promote=False,
                   gen2_carry={"expected": {"mode": "H", "payload": {"mass_kg": 1.}}},
                   gen2_probe={"q": [[0., 1., 2., 3.]]}, gen2_surface={"before": .7})
        monkeypatch.setitem(controls.ROWS, name, _digest(row))
        public.append(row)
    paths = {}
    for i, tag in enumerate(controls.WEIGHTS):
        branch, version = ("dr"+tag[4:], 9) if tag.startswith("prev") else (tag, 10)
        path = paths[tag] = tmp_path/f"{branch}-v{version}.npz"
        pin = save(path, np.full(SHAPE, float(i)), np.zeros(SHAPE), version)
        monkeypatch.setitem(controls.WEIGHTS, tag, pin)
    return public, paths


def test_comparison_matches_phase_actors_and_wrap_sources():
    assert controls.WEIGHTS == phase.WEIGHTS
    assert list(controls.ACTORS.items()) == list(phase.ACTORS.items())
    assert controls.ROWS == controls.wrap.ROWS
    assert controls.BATCHES == controls.wrap.BATCHES


@pytest.mark.parametrize("batch,start", [("base", 0), ("novel", 8)])
def test_worker_recovers_matched_rows(inputs, batch, start, monkeypatch):
    public, paths = inputs
    monkeypatch.setattr(worker, "roles", controls)
    rows = controls.expand(public, dict(reversed(list(paths.items()))), batch=batch)
    assert len(rows) == 32
    controls.check_panel(rows, batch=batch)
    originals = worker._panel([dict(c, boot=True) for c in rows])
    assert originals == [c for c in public[start:start+8] for _ in range(4)]
    assert [r["gen2_screen"] for r in rows] == ["off226101", "off226102", "prev226101", "prev226102"]*8
    for row, source in zip(rows, originals, strict=True):
        label = row["gen2_screen"]
        tag = controls.ACTORS[label]
        assert row["name"] == label+"-"+source["name"]
        assert row["robust"] == dict(mode="gen2", path=str(paths[tag]), sha256=controls.WEIGHTS[tag])
        assert row.get("ablate") == ("off" if label.startswith("off") else None)
    rows[0]["gen2_probe"]["q"][0][0] += .01
    assert public[start] == originals[0] and rows[1]["gen2_probe"] == originals[0]["gen2_probe"]
    with pytest.raises(ValueError):
        worker._panel(rows)


def test_reject_substituted_actor_or_changed_intervention(inputs):
    off, other, prev, _ = controls.expand(*inputs)[:4]
    missing = deepcopy(off)
    missing.pop("ablate")
    for row in (missing, dict(off, ablate="walk"), dict(prev, ablate="off"),
                dict(off, robust=other["robust"]), dict(prev, robust=off["robust"]),
                dict(off, robust=dict(off["robust"], sigma=0.)), dict(prev, train_block=1),
                dict(prev, n=501), dict(off, boot=1), dict(off, gen2_surface={"before": .8})):
        with pytest.raises(ValueError):
            controls.check_role(row, row["gen2_screen"])
    with pytest.raises(ValueError):
        controls.check_role(off, "off226102")
    with pytest.raises(ValueError):
        controls.wrap.check_role(off, "off226101")


def test_reject_unpaired_group_or_altered_sources(inputs):
    public, paths = inputs
    base = controls.expand(*inputs)
    novel = controls.expand(*inputs, batch="novel")
    for bad in ([], base[::-1], base[:-1], novel, base[:16]*2, base[:16]+novel[16:],
                [dict(base[0], boot=True), *base[1:]], [None, *base[1:]]):
        with pytest.raises(ValueError):
            controls.check_panel(bad, batch="base")
    for bad in (public[:8], public[::-1], public[:8]*2, [*public[:-1], dict(public[-1], n=502)]):
        with pytest.raises(ValueError):
            controls.expand(bad, paths)
    for bad in ({}, dict(paths, prev226101=paths["dr226101"]), dict(paths, nom226101=paths["dr226101"])):
        with pytest.raises(ValueError):
            controls.expand(public, bad)
    with pytest.raises(ValueError):
        controls.expand(public, paths, batch="all")


def test_checkpoint_file_and_version_rechecked(inputs, monkeypatch):
    public, paths = inputs
    prev = controls.expand(*inputs)[2]
    path = paths["prev226101"]
    path.write_bytes(b"changed")
    with pytest.raises(ValueError):
        controls.check_role(prev, "prev226101")
    path.unlink()
    pin = save(path, np.zeros(SHAPE), np.zeros(SHAPE), 10)
    monkeypatch.setitem(controls.WEIGHTS, "prev226101", pin)
    with pytest.raises(ValueError):
        controls.expand(public, paths)


def test_isolated_worker_import(inputs, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(controls.__file__).parent))
    spec = importlib.util.spec_from_file_location("go2_gen2_wrap_controls", controls.__file__)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "WEIGHTS", controls.WEIGHTS)
    monkeypatch.setattr(module.wrap, "ROWS", controls.ROWS)
    rows = module.expand(*inputs)
    module.check_panel(rows)
    assert module.check_role(dict(rows[2], boot=True), "prev226101") == inputs[0][0]
