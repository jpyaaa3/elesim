"""Dry-run a whole material block without selecting or updating a live policy."""
from copy import deepcopy

import numpy as np
import pytest

from workbench.research.analysis.go2_compound_score import commanded
from workbench.research.analysis.go2_gen2_surface_transport import practice_probe, rail_clearances
from workbench.research.experiments.go2_gen2_actor import SHAPE, save
from workbench.research.experiments.go2_gen2_carry import common_plant, validate
from workbench.research.experiments.go2_gen2_credit_clock import contract, training_reward
from workbench.research.experiments.go2_gen2_run import initialize
from workbench.research.experiments.go2_robust_reward import landing_cost
from workbench.research.support.go2_gen2_surface_schedule import (
    INITIAL, SEEDS, UPDATES, digest, scenes, signed,
)


def branches(folder, seed, index):
    paths = {}
    for label in ("nom", "dr"):
        source = (label if index else "dr")+str(seed)
        path = folder/f"{source}-v{INITIAL+index}.npz"
        if not path.exists():
            save(path, np.zeros(SHAPE), np.ones(SHAPE), INITIAL+index)
        paths[label+str(seed)] = path
    return paths


def test_repay_previous_budget_without_shortening_a_stop():
    fresh, retain, edge = sum(g.budget for g in UPDATES[:4]), UPDATES[4].budget, UPDATES[5].budget
    assert (fresh, retain-1920, edge+1920) == (46080, 15360, 15360)
    assert 4*sum(g.budget for g in UPDATES) == 307200


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("index", (0, 1, 4, 5))
def test_matched_clocks_and_registered_reserves(tmp_path, seed, index):
    group = UPDATES[index]
    cases = scenes(seed, index)
    plans = signed(cases, seed, index, branches(tmp_path, seed, index))
    nom, dr = plans.values()
    assert len(nom) == len(dr) == 2*(group.pairs+4)
    assert sum(c["n"]+c["tail"] for c in dr[:-8]) == group.budget
    for x, y in zip(nom, dr):
        assert x["robust"] == y["robust"]
        np.testing.assert_array_equal(commanded(x, x["n"]+300), commanded(y, y["n"]+300))
        assert contract(x).name == "flat"
        assert contract(y).name == ("flat" if index == 4 else "random")
    assert len(set(c["robust"]["noise"] for c in dr)) == len(dr)//2
    assert all(x["scene"] == y["scene"] for x, y in zip(dr, dr[-8:]))
    with pytest.raises(ValueError):
        scenes(seed, index, exposed=[cases[-1]["scene"]])


@pytest.mark.parametrize("index", (2, 3))
def test_boot_and_partial_trial_verify_the_same_carry(tmp_path, index):
    seed = SEEDS[0]
    paths = branches(tmp_path, seed, index)
    rows = scenes(seed, index)
    pin = digest(rows)
    probe = practice_probe(rows, pin)
    assert all(c["analysis_only"] and not c["promote"] and c["split"] != "train" for c in probe)
    assert [c["scene"] for c in rows] == [c["scene"] for c in probe]
    with pytest.raises(ValueError):
        practice_probe(rows[::-1], pin)
    margins = rail_clearances(probe)
    assert len(margins) == 8
    assert all(x["minimum_margin_mm"] > 0 and x["original_margin_mm"] > 0 for x in margins.values())
    assert digest(rows) == pin
    plans = signed(rows, seed, index, paths)
    nom, dr = plans.values()
    assert all(contract(c).name == "flat" and "gen2_carry" not in c for c in nom)
    initialize(dr, tmp_path, paths["dr"+str(seed)])
    assert common_plant(dr)["expected"]["mode"] == UPDATES[index].payload
    assert sum(c["n"]+300 for c in dr[:-8]) == UPDATES[index].budget
    interrupted = dict(dr[0], boot=True, training_limit=143)
    np.testing.assert_array_equal(validate(interrupted), validate(dr[0]))
    for changed in (dict(gen2_screen="base"), dict(credit_version=2),
                    dict(training_limit=1000), dict(gen2_diagonal_catch=False)):
        with pytest.raises(ValueError):
            validate(dict(interrupted, **changed))
    (tmp_path/"parent.npz").write_bytes(b"changed")
    with pytest.raises(ValueError, match="parent"):
        validate(interrupted)


def test_identical_start_and_immutable_endpoints(tmp_path):
    seed = SEEDS[0]
    paths = branches(tmp_path, seed, 0)
    cases = scenes(seed, 0)
    nom, dr = signed(cases, seed, 0, paths).values()
    assert nom[0]["parent_source"] == dr[0]["parent_source"] == f"dr{seed}"
    assert nom[0]["train_parent"]["sha256"] == dr[0]["train_parent"]["sha256"]
    for bad in (dict(credit_version=2), dict(credit_mode="old"), dict(stratum="edge"),
                dict(gen2_stage_three=False), dict(tail=220), dict(split="A"),
                dict(pair_index=12), dict(train_budget=10879), dict(push=True),
                dict(gen2_impacts={"stage": 4}),
                dict(parent_source=f"nom{seed}"), dict(gen2_screen="base")):
        with pytest.raises(ValueError):
            contract(dict(dr[0], **bad))
    with pytest.raises(ValueError):
        contract(dict(nom[0], gen2_surface=dr[0]["gen2_surface"]))
    forged = deepcopy(cases)
    forged[0]["key"] = "W"
    with pytest.raises(ValueError):
        signed(forged, seed, 0, paths)
    other = tmp_path/"other"
    other.mkdir()
    alt = other/paths[f"nom{seed}"].name
    save(alt, np.ones(SHAPE), np.ones(SHAPE), INITIAL)
    with pytest.raises(ValueError, match="different initial"):
        signed(cases, seed, 0, dict(paths, **{f"nom{seed}": alt}))


def test_clock_separates_late_stand_and_extra_guard(tmp_path):
    seed = SEEDS[0]
    nom, dr = signed(scenes(seed, 0), seed, 0, branches(tmp_path, seed, 0)).values()

    def reward(c, delay=100, bad_guard=False):
        n, steps = c["n"], c["n"]+300
        r = np.zeros((steps+1, 59))
        r[:, 0] = np.arange(steps+1)
        r[:, 56:59] = commanded(c, steps)
        r[:, 10:14] = 50.
        r[0, 9] = 1.
        r[n+delay+1:, 9] = 1.
        if bad_guard:
            r[n+250, 9] = 0.
        return training_reward(c, r, np.full((steps+1, 4), .2),
                               np.zeros((steps, 50)), np.full(steps, "walk"), False, False)

    for c in (nom[0], dr[0]):
        result = reward(c)
        assert len(result) == c["n"]+300 and result[349] < -10.
    assert reward(nom[0])[-80:].sum() == 0.
    assert reward(nom[0], bad_guard=True)[-80:].sum() == -18.
    assert reward(nom[0], delay=141).sum() < reward(nom[0], delay=140).sum()-8.
    assert reward(dr[0], delay=200).sum() > reward(dr[0], delay=201).sum()+8.


def test_stalled_preload_matches_previous_worker():
    s = np.zeros((40, 59))
    s[:, 10:13] = 40.
    phase = np.full(len(s), "place_RR")
    phase[19:29] = "transfer"
    expected = np.zeros(len(s))
    expected[17:29] = .04
    for end in range(1, len(s)+1):
        cost = landing_cost(s[:end], phase[:end], transfer_support=True)
        np.testing.assert_equal(cost, expected[:end])
    assert not landing_cost(s, phase).any()
