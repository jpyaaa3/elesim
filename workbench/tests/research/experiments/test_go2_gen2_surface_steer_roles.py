"""Both steering arms must use exactly the same unmodified public v9 inputs."""
from copy import deepcopy
import importlib.util
import json
import sys

import pytest

from workbench.research.experiments import go2_gen2_surface_phase_roles as phase
from workbench.research.experiments import go2_gen2_surface_roles as public
from workbench.research.experiments import go2_gen2_surface_steer_roles as steer
from workbench.tests.research.experiments.test_go2_gen2_surface_phase_roles import inputs


def test_exact_four_targets_and_identical_serialized_plans(inputs):
    groups, weights = inputs
    initial = deepcopy(groups)
    assert steer.TARGETS == phase.TARGETS
    names = []
    for i, (key, labels) in phase.TARGETS.items():
        full = public.expand(groups[i], weights, version=9)
        expected = [c for c in full if c["key"] == key and c["gen2_screen"] in labels]
        first = steer.expand(groups[i], weights, index=i)
        second = steer.expand(tuple(groups[i]), weights, index=i)
        assert json.dumps(expected) == json.dumps(first) == json.dumps(second)
        assert all("ablate" not in c for c in first)
        steer.check_panel(tuple(dict(c, boot=True) for c in second))
        for row in first:
            public.check_role(row, row["gen2_screen"])
            steer.check_role(row, row["gen2_screen"])
            names.append(row["name"])
    assert names == ["dr226102-surface3-carry-1-SE", "dr226102-surface3-carry-2-SQ",
                     "dr226101-surface3-carry-3-AQ", "dr226102-surface3-carry-3-AQ"]
    assert initial == groups


def test_no_other_public_role_is_admissible(inputs):
    groups, weights = inputs
    for i, cases in enumerate(groups):
        for row in public.expand(cases, weights):
            label = row["gen2_screen"]
            if i in steer.TARGETS:
                key, labels = steer.TARGETS[i]
                if row["key"] == key and label in labels:
                    continue
            with pytest.raises(ValueError):
                steer.check_role(row, label)


def test_originals_and_unselected_checkpoints_must_be_complete(inputs):
    groups, weights = inputs
    for index in (0, 2, True, 1., "1", 4, None):
        with pytest.raises(ValueError):
            steer.expand(groups[1], weights, index=index)
    for bad in (None, [], groups[1][1:], groups[1][::-1],
                [dict(groups[1][0], n=485), *groups[1][1:]]):
        with pytest.raises(ValueError):
            steer.expand(bad, weights, index=1)
    for bad in ({"dr226102": weights["dr226102"]}, dict(weights, nom226101=weights["dr226101"])):
        with pytest.raises(ValueError):
            steer.expand(groups[1], bad, index=1)


def test_one_complete_group_in_seed_order(inputs):
    groups, weights = inputs
    one = steer.expand(groups[1], weights, index=1)
    two = steer.expand(groups[3], weights, index=3)
    for rows in ([], None, [None], two[::-1], two[1:], two+one, [two[0], *one], two[:1]*2,
                 one*2, public.expand(groups[1], weights), phase.expand(groups[1], weights, index=1)):
        with pytest.raises(ValueError):
            steer.check_panel(rows)


def test_replay_authenticates_scene_actor_and_boot_without_stripping_fields(inputs):
    groups, weights = inputs
    row, = steer.expand(groups[1], weights, index=1)
    proof = row["gen2_surface_roles"]
    for change in (dict(name="steer-"+row["name"]), dict(ablate=None), dict(ablate="off_walk"),
                   dict(boot=False), dict(boot=1), dict(n=42), dict(train_block=0), dict(split="A"),
                   dict(promote=True), dict(analysis_only=False), dict(robust={}),
                   dict(gen2_screen="dr226101"), dict(gen2_surface_roles=dict(proof, version=15)),
                   dict(gen2_surface_roles=dict(proof, index=True)),
                   dict(gen2_surface_roles=dict(proof, rows=proof["rows"][::-1]))):
        with pytest.raises(ValueError):
            steer.check_panel([dict(row, **change)])
    weights["dr226102"].write_bytes(weights["dr226101"].read_bytes())
    with pytest.raises(ValueError):
        steer.check_role(dict(row, boot=True), "dr226102")


def test_bare_worker_import(inputs, monkeypatch):
    groups, weights = inputs
    monkeypatch.setitem(sys.modules, "go2_gen2_surface_roles", public)
    spec = importlib.util.spec_from_file_location("go2_gen2_surface_steer_roles", steer.__file__)
    worker = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(worker)
    worker.check_panel(steer.expand(groups[2], weights, index=2))
