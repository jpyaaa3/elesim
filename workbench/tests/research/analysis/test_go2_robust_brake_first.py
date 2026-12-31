"""Check block reversal, matched physical schedules and disjoint saved heads."""
from copy import deepcopy
import json

import numpy as np
import pytest

from workbench.research.analysis import go2_robust_brake_first as xb
from workbench.research.experiments.go2_robust_crossed_plan import crossed
from workbench.tests.research.analysis import test_go2_robust_varied_audit as fixture


@pytest.mark.parametrize("seed", xb.SEEDS)
@pytest.mark.parametrize("randomized", [True, False])
def test_registered_xc_rows_follow_their_block(tmp_path, seed, randomized):
    path = tmp_path/"jg05/plans/jg05.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(fixture.development()))
    original = crossed(tmp_path, seed, randomized, fixture.INITIAL)
    plan = xb.brake_first(tmp_path, seed, randomized, fixture.INITIAL)
    xb.verify_order(original, plan)
    with pytest.raises(ValueError, match="unmatched"):
        xb.audit._registration(plan, plan, fixture.INITIAL)
    blocks = [plan[:256], plan[256:]]
    if randomized:
        # A synthetic development anchor has no certified arm path.
        with pytest.raises(ValueError, match="arm certificate"):
            xb.audit._registration(plan, plan, fixture.INITIAL, brake_first=True)
    else:
        assert xb.audit._registration(json.loads(json.dumps(plan)), plan, fixture.INITIAL,
                                      brake_first=True)[-1] == blocks
    assert [len(b) for b in blocks] == [256, 320]
    assert [sum(c["n"]+220 for c in b if not c["train_reserve"])
            for b in blocks] == [76064, 94864]
    for block, cases in enumerate(blocks):
        before = [c for c in original if c["train_block"] == 1-block]
        for old, new in zip(before, cases, strict=True):
            assert {key for key in old if old[key] != new[key]} == {"name", "train_block"}
    for mutate in ("noise", "reserve", "order"):
        changed = deepcopy(plan)
        if mutate == "noise":
            changed[0]["robust"]["noise"] += 1
        elif mutate == "reserve":
            changed[-1]["noise_seed"] += 1
        else:
            changed[:4] = changed[2:4]+changed[:2]
        with pytest.raises(ValueError, match="changed XC"):
            xb.verify_order(original, changed)


@pytest.mark.parametrize("array", [0, 1])
def test_checkpoints_guard_all_four_command_geometries(array):
    first = [np.zeros(xb.SHAPE), np.zeros(xb.SHAPE), 1]
    for values in first[:2]:
        values.reshape(4, 9, -1)[:, 3:7, 0] = 1.
    final = deepcopy(first)
    final[-1] = 2
    final[0].reshape(4, 9, -1)[:, [0, 1, 2, 7, 8], 0] = .2
    assert xb.verify_updates(first, final) == dict(braking_heads=16, walking_heads=20)
    final[array][33, 0] += 1e-13
    with pytest.raises(ValueError, match="changed braking"):
        xb.verify_updates(first, final)
    first[array][35, 0] = 1e-13
    with pytest.raises(ValueError, match="walking head"):
        xb.verify_updates(first, final)


def test_two_updates_replay_with_real_context_fit(tmp_path, monkeypatch):
    small_plan = fixture._small_plan

    def reversed_plan(initial):
        rows = small_plan(initial)
        return [dict(c, train_block=i//2, name=rows[i]["name"])
                for i, c in enumerate(rows[2:]+rows[:2])]

    monkeypatch.setattr(fixture, "_small_plan", reversed_plan)
    monkeypatch.setattr(xb.audit.sensors, "domain_checks", lambda z, c: ({}, []))
    folder = tmp_path/"xb02"
    plan, _, _ = fixture._fixture(folder)
    role, _, _, files = xb.audit.one(folder, plan, brake_first=True)
    checkpoints = []
    for i in (1, 2):
        path = folder/"results"/f"{role}-v{i}.npz"
        checkpoints.append(xb.load(path, files[str(path.relative_to(tmp_path))]))
    xb.verify_updates(*checkpoints)
