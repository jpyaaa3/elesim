"""Train-only scene, parent and physics-clock checks without a rollout."""
from copy import deepcopy

import numpy as np
import pytest

from workbench.research.experiments.go2_gen2_actor import SHAPE, save
from workbench.research.experiments.go2_gen2_carry import commanded_path
from workbench.research.experiments.go2_gen2_credit_clock import contract, moving_load_clock
from workbench.research.experiments.go2_robust_factor_design import COMMANDS
from workbench.research.support import go2_gen2_brake_practice as practice
from workbench.research.support.go2_gen2_criteria import criteria
from workbench.research.support.go2_gen2_stage_two_development import scene_id


@pytest.fixture(scope="module")
def plans(tmp_path_factory):
    root = tmp_path_factory.mktemp("paired-brake")
    parents = {tag: root / f"{tag}-v9.npz" for tag in practice.V9}
    pins = {tag: save(path, np.full(SHAPE, float(i)), np.zeros(SHAPE), updates=9)
            for i, (tag, path) in enumerate(parents.items())}
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(practice, "V9", pins)
        return practice.plans(parents, exposed={"a"*64})


def test_fixed_strokes_and_release_times():
    seen = set()
    for seed in (226101, 226102):
        cases = practice.allocations(seed)
        assert tuple(c["key"] for c in cases) == COMMANDS
        assert sum(c["n"] for c in cases) == 3360
        assert sum(c["n"] % 2 for c in cases) == 4
        for c in cases:
            assert c["n"] not in seen and 364 <= c["n"] <= 476
            seen.add(c["n"])
            assert 0 < c["n"]-2*c["half_ticks"] <= 10
            assert 15 <= c["span_mm"] <= 65
    with pytest.raises(ValueError):
        practice.allocations(226103)


def test_one_train_only_update_per_actor(plans):
    seen = set()
    assert set(plans) == set(practice.V9)
    for tag, rows in plans.items():
        loaded = tag.startswith("dr")
        assert len(rows) == 20
        assert sum(c["n"] + c["tail"] for c in rows[:16]) == 11520
        assert [c["scene"] for c in rows[16:]] == [c["scene"] for c in rows[:4]]
        for i, (pos, neg) in enumerate(zip(rows[::2], rows[1::2], strict=True)):
            assert pos["robust"]["sign"] == 1
            assert neg["robust"] == dict(pos["robust"], sign=-1)
            assert pos["key"] == neg["key"] == COMMANDS[i % 8]
            assert pos["scene"] == neg["scene"] == scene_id(pos) == scene_id(neg)
            if i < 8:
                assert pos["scene"] not in seen
                seen.add(pos["scene"])
            for c in (pos, neg):
                assert c["branch"] == c["parent_source"] == c["train_parent"]["branch"] == tag
                assert c["train_parent"]["updates"] == 9
                assert c["gen2_brake_only"] is c["robust"]["brake_only"] is True
                assert c["gen2_stage_two"] is True and c["split"] == "train"
                assert contract(c) == moving_load_clock(c, criteria(c))
                assert contract(c).name == ("random" if loaded else "flat")
            if loaded:
                plant = pos["gen2_carry"]["expected"]
                assert plant["mode"] == "H" and plant["payload"]["mass_kg"] == .5
                assert np.ptp(commanded_path(pos)[:, 0]) > .015
            else:
                assert not {"gen2_carry", "gen2_probe", "dynamic"}.intersection(pos)
                assert pos["gen2_ideal"] and pos["gen2_walk_support"] == "gravity"
    assert len(seen) == 32
    for seed in (226101, 226102):
        for nominal, loaded in zip(plans[f"nom{seed}"], plans[f"dr{seed}"], strict=True):
            assert nominal["robust"] == loaded["robust"]
            assert nominal["n"] == loaded["n"] and nominal["tail"] == loaded["tail"] == 300


@pytest.mark.parametrize("tag", ["dr226101", "nom226102"])
def test_physical_overlap_ignores_user_labels(plans, tag):
    rows = deepcopy(plans[tag])
    forbidden = rows[0]["scene"]
    rows[0].update(scene="b"*64, name="renamed")
    with pytest.raises(ValueError, match="reserved"):
        practice._register(rows, {forbidden})


def test_require_prior_inventory_and_exact_parent_pins(tmp_path):
    for invalid in ([], ["bad"], "a"*64, {"b"*64: 123}):
        with pytest.raises(ValueError):
            practice.plans({}, exposed=invalid)
    parents = {tag: tmp_path / f"{tag}-v9.npz" for tag in practice.V9}
    with pytest.raises(ValueError, match="parent"):
        practice.plans(parents, exposed={"1"*64})
    with pytest.raises(ValueError, match="paired"):
        practice.plans({}, exposed={"1"*64})
