"""Check the unloaded public ledger without running a physics worker."""
from collections import Counter
from hashlib import sha256
import json

import numpy as np
import pytest

from workbench.research.analysis.go2_compound_score import commanded
from workbench.research.experiments.go2_compound_trial import command, registration, supported_training
from workbench.research.experiments.go2_robust_factor_design import COMMANDS
from workbench.research.support import go2_gen2_surface_unloaded as plan
from workbench.research.support.go2_gen2_criteria import RANDOM, criteria
from workbench.research.support.go2_gen2_stage_two_development import scene_id
from workbench.research.support.go2_gen2_surface_commands import case_for
from workbench.research.support.go2_gen2_surface_plan import mirror


@pytest.mark.parametrize("stratum", ["friction", "friction_reverse"])
def test_fixed_home_d2_registration_and_command_stream(stratum):
    cases = json.loads(json.dumps(plan.materialize(stratum), allow_nan=False))
    ledger = plan.register()
    rows = plan.registered(cases, stratum)
    assert ledger["records"][stratum] == rows
    assert ledger["analysis_only"] and ledger["promote"] is False
    assert len(rows) == len({c["name"] for c in cases}) == 32
    assert tuple(c["key"] for c in cases) == COMMANDS * 4
    assert {c["n"]//2 % 24 for c in cases} == set(range(24))
    assert len({c["n"] % 48 for c in cases}) == 32
    signs = Counter()
    for j, (c, record) in enumerate(zip(cases, rows, strict=True)):
        drive = case_for(seed=2703227, split="surface_unloaded", stratum=stratum,
                         index=j//8, key=c["key"])
        assert all(c[k] == v for k, v in drive.items())
        assert c["seed"] == 2703227 and c["split"] == "surface_unloaded"
        assert c["stratum"] == stratum and c["scene"] == record["scene"] == scene_id(c)
        assert c["path"] == "D2" and c["gen2_walk_support"] == "gravity"
        assert c["gen2_terminal"] == "angular135" and c["promote"] is False
        assert all(c[k] is True for k in ("gen2_ideal", "arm_diagnostics", "analysis_only",
                   "gen2_stage_two", "gen2_stage_three", "gen2_diagonal_catch", "reflect_current"))
        assert not {"gen2_carry", "dynamic", "gen2_probe", "gen2_first", "gen2_screen",
                    "correction", "robust", "ablate", "train_block", "domain"}.intersection(c)
        assert not supported_training(c) and criteria(c) == RANDOM and c["tail"] == 300
        assert registration(c, "test", "")[0] == c
        n = c["n"]
        u = commanded(c, n+c["tail"])
        assert sha256(u.astype("<f8").tobytes()).hexdigest() == record["command_sha256"]
        assert record["events"] == [[0, command(c["key"]).tolist()], *c.get("switch", []),
                                    [n, [0., 0., 0.]]]
        assert u[:n].any(axis=1).all() and not u[n:].any()
        if stratum == "friction":
            assert "switch" not in c and 350 <= n <= 500
            continue
        (tick, target), = c["switch"]
        assert 80 <= tick <= 300 and 80 <= n-tick <= 300
        assert np.array_equal(u[tick], target) and np.array_equal(u[tick-1], u[0])
        assert np.array_equal(u[tick+tick%2], target)
        axis = np.flatnonzero(u[tick] != u[0]).item()
        assert target[axis] == -u[0, axis] != 0.
        signs[axis, np.sign(target[axis])] += 1
    if stratum == "friction_reverse":
        assert signs == {(axis, sign): 8 if axis == 2 else 4
                         for axis in (0, 1, 2) for sign in (-1, 1)}


def test_nominal_center_crossings_include_all_returns_after_switch():
    steady, reverse = plan.register()["records"].values()
    straight = [r["nominal_center_crossings"] for r in steady if r["nominal_center_crossings"]]
    assert len(straight) == 16
    assert all(len(seq) == 1 and seq[0]["from_switch_ticks"] is None
               and 167 <= seq[0]["tick"] <= 186 for seq in straight)
    early, returns = [], {}
    for record in reverse:
        changes = record["nominal_center_crossings"]
        if not changes:
            continue
        switch = record["events"][1][0]
        assert all(e["tick"]-switch == e["from_switch_ticks"] for e in changes)
        assert [e["to"] for e in changes] == ["after", "before", "after"][:len(changes)]
        early.append(changes[0]["from_switch_ticks"])
        if len(changes) > 1:
            returns[record["name"]] = [e["from_switch_ticks"] for e in changes[1:]]
    assert len(early) == 16 and (min(early), max(early)) == (-153, -31)
    assert returns == {"surface3-friction_reverse-0-WQ": [51, 244],
                       "surface3-friction_reverse-0-AE": [71],
                       "surface3-friction_reverse-2-AQ": [57]}


def test_previous_exposure_is_independent_of_label_date_and_reflection():
    ledger = plan.register(exposed={"b"*64, "a"*64})
    assert ledger["exposed"] == ["a"*64, "b"*64]
    assert len({r["scene"] for rows in ledger["records"].values() for r in rows}) == 64
    c = plan.materialize("friction_reverse")[0]
    tick, (x, y, yaw) = c["switch"][0]
    reflected = dict(c, key="WE", switch=[[tick, [x, -y, -yaw]]],
                     gen2_surface=mirror(c["gen2_surface"]), name="old", date="earlier",
                     seed=1, split="train", tail=220)
    assert scene_id(reflected) == c["scene"]
    with pytest.raises(ValueError, match="exposed"):
        plan.register(exposed=[scene_id(reflected)])
    with pytest.raises(ValueError, match="fingerprint"):
        plan.register(exposed=["not-an-id"])
    with pytest.raises(ValueError, match="stratum"):
        plan.materialize("friction_load_arm")


@pytest.mark.parametrize("field", ["repeat", "clock", "actor", "surface", "release"])
def test_saved_list_must_match_the_registered_plan_even_with_a_recomputed_scene(field):
    cases = plan.materialize("friction_reverse")
    c = cases[0]
    if field == "repeat":
        cases[-1] = c
    elif field == "clock":
        c["switch"][0][0] += 1
    elif field == "actor":
        c["gen2_screen"] = "base"
    elif field == "surface":
        c["gen2_surface"]["offset_m"] += .01
    else:
        c["switch"][0][1] = [0., 0., 0.]
    c["scene"] = scene_id(c)
    with pytest.raises(ValueError, match="changed"):
        plan.registered(cases, "friction_reverse")
