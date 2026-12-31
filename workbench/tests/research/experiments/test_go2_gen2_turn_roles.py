"""Check the switched leg input and unchanged arm input independently."""
from copy import deepcopy
import importlib.util
from pathlib import Path

import numpy as np
import pytest

from workbench.research.analysis.go2_compound_score import commanded
from workbench.research.experiments import go2_gen2_phase_worker as worker
from workbench.research.experiments import go2_gen2_turn_roles as turn
from workbench.research.experiments.go2_gen2_actor import SHAPE, save
from workbench.research.support import go2_gen2_turn_panel as panel
from workbench.tests.research.support.go2_gen2_phase_fixture import registered_inputs


@pytest.fixture(scope="module")
def public():
    return panel.materialize(registered_inputs())


@pytest.fixture(params=["candidate", "controls"])
def registry(request, tmp_path, monkeypatch):
    reg = turn if request.param == "candidate" else turn.controls
    weights = {}
    for i, tag in enumerate(reg.WEIGHTS):
        prev = tag.startswith("prev")
        branch, version = ("dr"+tag[4:], 9) if prev else (tag, 10)
        path = weights[tag] = tmp_path/f"{branch}-v{version}.npz"
        pin = save(path, np.full(SHAPE, float(i)), np.zeros(SHAPE), version)
        monkeypatch.setitem(reg.WEIGHTS, tag, pin)
    monkeypatch.setattr(worker, "roles", reg)
    return reg, weights


@pytest.mark.parametrize("batch", ["overlap", "control"])
def test_single_yaw_reversal_never_changes_arm_path(public, registry, batch):
    reg, weights = registry
    trials = reg.expand(public, weights, batch=batch)
    reg.check_panel(trials, batch=batch)
    reg.check_panel([dict(c, boot=True) for c in trials])
    assert worker.common_plant(trials)["expected"]["payload"]["mass_kg"] == .5
    size = len(reg.ACTORS)
    assert len(trials) == 8*size
    for i, key in enumerate(reg.BATCHES[batch]):
        group = trials[i*size:(i+1)*size]
        assert [c["gen2_screen"] for c in group] == list(reg.ACTORS)
        switched = public[list(turn.ROWS).index(key)]
        original = panel.restore(switched)
        assert original == turn.source(switched)
        clock = panel.TICKS[key]
        u = commanded(original, original["n"])
        u[clock:original["n"], 2] *= -1
        for c in group:
            label = c["gen2_screen"]
            assert c["robust"]["path"] == str(weights[reg.ACTORS[label]])
            assert reg.turn_row(c, label) == switched
            assert reg.check_role(c, label) == original
            np.testing.assert_array_equal(worker.arm_targets(dict(c, boot=True)), worker.path.trajectory(original))
            np.testing.assert_array_equal(commanded(c, c["n"]), u)
            assert c.get("ablate") == ("off" if label.startswith("off") else None)


def test_panel_rejects_missing_mixed_or_reordered_rows(public, registry):
    reg, weights = registry
    a, b = (reg.expand(public, weights, batch=k) for k in reg.BATCHES)
    for rows in (a[:-1], a[::-1], b, [b[0], *a[1:]], [dict(a[0], boot=True), *a[1:]]):
        with pytest.raises(ValueError):
            reg.check_panel(rows, batch="overlap")
    for inputs in (public[:-1], public[::-1], [*public[:-1], panel.restore(public[-1])]):
        with pytest.raises(ValueError):
            reg.expand(inputs, weights)
    for branch in ("wq", "base", None):
        with pytest.raises(ValueError):
            reg.expand(public, weights, batch=branch)


def test_switched_rows_cannot_be_relabelled_or_retimed(public, registry):
    reg, weights = registry
    first, second = reg.expand(public, weights)[:2]
    label = first["gen2_screen"]
    tick, vector = first["switch"][0]
    missing = deepcopy(first)
    del missing["switch"]
    for row in (missing, dict(first, switch=[[tick+2, vector]]),
                dict(first, switch=[[tick, [0., 0., 0.]]]), dict(first, switch=first["switch"]*2),
                dict(first, scene=public[1]["scene"]), dict(first, key="WE"),
                dict(first, train_block=2), dict(first, boot=False), dict(first, ablate="walk"),
                dict(first, robust=second["robust"]), dict(first, robust=dict(first["robust"], sigma=.1))):
        for check in (reg.check_role, reg.turn_row):
            with pytest.raises(ValueError):
                check(row, label)
    with pytest.raises(ValueError):
        reg.check_role(first, second["gen2_screen"])
    weights[reg.ACTORS[label]].write_bytes(b"substituted")
    with pytest.raises(ValueError):
        reg.check_role(first, label)


def test_worker_can_import_without_support_tree(public, registry, monkeypatch):
    reg, weights = registry
    monkeypatch.syspath_prepend(str(Path(turn.__file__).parent))
    spec = importlib.util.spec_from_file_location("go2_gen2_turn_roles", turn.__file__)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    isolated = module if reg is turn else module.controls
    for k, v in reg.WEIGHTS.items():
        monkeypatch.setitem(isolated.WEIGHTS, k, v)
    isolated.check_panel(isolated.expand(public, weights))
