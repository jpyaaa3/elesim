"""Synthetic coverage of the isolated v9 surface phase worker."""
from copy import deepcopy
import importlib.util
import sys

import numpy as np
import pytest

from workbench.research.experiments import go2_gen2_actor as actor
from workbench.research.experiments import go2_gen2_surface_phase_roles as phase
from workbench.research.experiments import go2_gen2_surface_roles as public


@pytest.fixture
def inputs(tmp_path, monkeypatch):
    groups = [[dict(key=key, name=f"surface3-carry-{i}-{key}",
                    split="surface_transport", analysis_only=True, promote=False,
                    gen2_stage_three=True, n=487, scene=f"fixture-{i}")
               for key in public.KEYS] for i in range(4)]
    pins = tuple(public._digest([public._digest(c) for c in group]) for group in groups)
    monkeypatch.setattr(public, "PANELS", pins)
    paths, digests = {}, {}
    for i, tag in enumerate(public.V9):
        paths[tag] = tmp_path / f"{tag}-v9.npz"
        weights = np.full(actor.SHAPE, (i+1)/100.)
        digests[tag] = actor.save(paths[tag], weights, np.zeros_like(weights), updates=9)
    monkeypatch.setattr(public, "V9", digests)
    return groups, paths


def test_exact_sixteen_rows_and_originals_unchanged(inputs):
    groups, paths = inputs
    before = deepcopy(groups)
    names = []
    for index, key, labels in [(1, "SE", ["dr226102"]), (2, "SQ", ["dr226102"]),
                               (3, "AQ", ["dr226101", "dr226102"])]:
        original = public.expand(groups[index], paths, version=9)
        assert len(original) == 56
        rows = phase.expand(groups[index], paths, index=index)
        expected = []
        for label in labels:
            name = f"{label}-surface3-carry-{index}-{key}"
            parent, = [c for c in original if c["name"] == name]
            for mask in ("off_walk", "off_prebrake", "off_decel", "off_land"):
                expected.append(dict(parent, name=f"{mask}-{name}", ablate=mask))
        assert rows == expected
        phase.check_panel(tuple(dict(c, boot=True) for c in rows))
        for row in rows:
            phase.check_role(row, row["gen2_screen"])
            with pytest.raises(ValueError):
                public.check_role(row, row["gen2_screen"])
        names.extend(r["name"] for r in rows)
    assert len(set(names)) == len(names) == 16 and groups == before


def test_reject_other_panels_and_weights(inputs):
    groups, paths = inputs
    for index in (0, True, 1.0, "1", 2, 4):
        with pytest.raises(ValueError):
            phase.expand(groups[1], paths, index=index)
    for cases in (groups[1][1:], groups[1][::-1], [dict(groups[1][0], n=91), *groups[1][1:]]):
        with pytest.raises(ValueError):
            phase.expand(cases, paths, index=1)
    for bad in (dict(paths, dr226102=paths["dr226101"]), {"dr226102": paths["dr226102"]}):
        with pytest.raises(ValueError):
            phase.expand(groups[1], bad, index=1)


def test_complete_single_assembly_seed_major_order(inputs):
    groups, paths = inputs
    rows = phase.expand(groups[3], paths, index=3)
    other = phase.expand(groups[1], paths, index=1)
    for bad in ([], None, rows[1:], rows[:4], rows + rows, rows[::-1], rows[4:] + rows[:4],
                rows[:4] * 2, [rows[1], *rows[1:]], rows[:4] + other, [None, *rows[1:]]):
        with pytest.raises(ValueError):
            phase.check_panel(bad)


def test_mask_cannot_reauthorize_scene_checkpoint_or_role(inputs):
    groups, paths = inputs
    rows = phase.expand(groups[1], paths, index=1)
    row = rows[0]
    proof = row["gen2_surface_roles"]
    for change in (dict(ablate="off"), dict(ablate="off_settle"), dict(ablate="off_land"),
                   dict(name=row["name"][9:]), dict(boot=False), dict(n=485), dict(split="A"),
                   dict(split="B"), dict(train_block=0), dict(promote=True), dict(analysis_only=False),
                   dict(gen2_screen="dr226101"), dict(key="SQ"), dict(robust={}),
                   dict(gen2_surface_roles=dict(proof, version=15)),
                   dict(gen2_surface_roles=dict(proof, index=True)),
                   dict(gen2_surface_roles=dict(proof, rows=proof["rows"][::-1]))):
        with pytest.raises(ValueError):
            phase.check_panel([dict(row, **change), *rows[1:]])
    for case in public.expand(groups[1], paths):
        if case["key"] != "SE" or case["gen2_screen"] != "dr226102":
            with pytest.raises(ValueError):
                phase.check_role(dict(case, ablate="off_walk", name="off_walk-" + case["name"]),
                                 case["gen2_screen"])
    paths["dr226102"].write_bytes(paths["nom226102"].read_bytes())
    with pytest.raises(ValueError):
        phase.check_role(row, "dr226102")


def test_isolated_worker_import(inputs, monkeypatch):
    groups, paths = inputs
    monkeypatch.setitem(sys.modules, "go2_gen2_surface_roles", public)
    spec = importlib.util.spec_from_file_location("go2_gen2_surface_phase_roles", phase.__file__)
    worker = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(worker)
    worker.check_panel(phase.expand(groups[2], paths, index=2))
