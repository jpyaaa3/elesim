"""Bind each public phase790 control to its exact actor, arm clock and source."""
from copy import deepcopy

import numpy as np
import pytest

from workbench.research.experiments import go2_gen2_phase_controls as controls
from workbench.research.experiments import go2_gen2_phase_worker as worker
from workbench.research.experiments.go2_gen2_actor import SHAPE, save
from workbench.research.experiments.go2_gen2_brake_roles import V9
from workbench.tests.research.support.go2_gen2_phase_fixture import registered_inputs


@pytest.fixture(scope="module")
def public():
    return registered_inputs()


@pytest.fixture
def paths(tmp_path, monkeypatch):
    result = {}
    for i, tag in enumerate(controls.WEIGHTS):
        previous = tag.startswith("prev")
        branch = "dr"+tag[4:] if previous else tag
        version = 9 if previous else 10
        path = result[tag] = tmp_path/f"{branch}-v{version}.npz"
        pin = save(path, np.full(SHAPE, float(i)), np.zeros(SHAPE), version)
        monkeypatch.setitem(controls.WEIGHTS, tag, pin)
    return result


def test_checkpoints_match_screen857():
    assert controls.WEIGHTS == dict(controls.phase.WEIGHTS, prev226101=V9["dr226101"],
                                    prev226102=V9["dr226102"])


@pytest.mark.parametrize("batch", ["overlap", "control"])
def test_off_and_previous_follow_identical_registered_motion(public, paths, batch, monkeypatch):
    monkeypatch.setattr(worker, "roles", controls)
    trials = controls.expand(public, paths, batch=batch)
    assert len(trials) == 32
    controls.check_panel(trials, batch=batch)
    assert worker.common_plant(trials)["expected"]["payload"]["mass_kg"] == .5
    sources = {(r["seed"], r["key"]): r for r in public}
    for i, key in enumerate(controls.BATCHES[batch]):
        group = trials[4*i:4*i+4]
        assert [r["gen2_screen"] for r in group] == ["off226101", "off226102", "prev226101", "prev226102"]
        reference = worker.path.trajectory(sources[key])
        for trial in group:
            tag = trial["gen2_screen"]
            parent = "dr"+tag[3:] if tag.startswith("off") else tag
            assert trial.get("ablate") == ("off" if tag.startswith("off") else None)
            assert trial["robust"]["path"] == str(paths[parent])
            assert controls.check_role(trial, tag) == sources[key]
            np.testing.assert_array_equal(worker.arm_targets(dict(trial, boot=True)), reference)


def test_only_one_unmixed_panel_in_original_order(public, paths):
    rows = controls.expand(public, paths)
    control = controls.expand(public, paths, batch="control")
    for invalid in (rows[:-1], rows[::-1], rows[:4]+rows[4:8]*7, rows[:16]+control[16:],
                    [dict(rows[0], boot=True)]+rows[1:], control):
        with pytest.raises(ValueError):
            controls.check_panel(invalid, batch="overlap")
    for sources, weights, batch in ((public[::-1], paths, "control"), (public, paths, "wq"),
                                    (public, dict(paths, nom226101=paths["dr226101"]), "overlap"),
                                    (public, dict(paths, prev226101=paths["dr226101"]), "overlap")):
        with pytest.raises(ValueError):
            controls.expand(sources, weights, batch=batch)


def test_replay_rejects_wrong_branch_or_changed_row(public, paths):
    off, other, previous, _ = controls.expand(public, paths)[:4]
    missing = deepcopy(off)
    missing.pop("ablate")
    for row in (missing, dict(off, ablate="walk"), dict(previous, ablate="off"),
                dict(off, robust=previous["robust"]), dict(off, robust=other["robust"]),
                dict(off, robust=dict(off["robust"], sign=1)), dict(off, train_block=1),
                dict(off, n=off["n"]+1), dict(off, boot=False), dict(previous, gen2_brake_sweep={})):
        with pytest.raises(ValueError):
            controls.check_role(row, row["gen2_screen"])
    with pytest.raises(ValueError):
        controls.check_role(off, "off226102")
    with pytest.raises(ValueError):
        controls.phase.check_role(off, "off226101")
