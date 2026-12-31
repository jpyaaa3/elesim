"""Offline generation of eight unsigned D2 practice inputs per group."""
from collections import Counter
import json

import numpy as np
import pytest

from workbench.research.analysis.go2_compound_score import commanded
from workbench.research.experiments.go2_compound_trial import command
from workbench.research.experiments.go2_gen2_surface import surface
from workbench.research.experiments.go2_robust_factor_design import COMMANDS
from workbench.research.support import go2_gen2_surface_practice as practice
from workbench.research.support import go2_gen2_surface_unloaded as public
from workbench.research.support.go2_gen2_criteria import FLAT, RANDOM, criteria
from workbench.research.support.go2_gen2_stage_two_development import scene_id

TOTAL = dict(friction=3040, friction_reverse=2480, edge=4320, retain=3360)


@pytest.mark.parametrize("seed", (226101, 226102))
@pytest.mark.parametrize("kind", TOTAL)
def test_eight_unsigned_d2_scenes_keep_whole_and_partial_budgets(kind, seed):
    previous = {c["scene"] for s in public.STRATA for c in public.materialize(s)}
    for epoch in (0, 1, 5):
        rows = practice.materialize(kind, seed=seed, epoch=epoch, exposed=previous)
        repeated = practice.materialize(kind, seed=seed, epoch=epoch)
        assert rows == json.loads(json.dumps(repeated, allow_nan=False))
        assert len(rows) == len({c["scene"] for c in rows}) == len({c["name"] for c in rows}) == 8
        assert len({c["n"]//2 % 24 for c in rows}) == 8
        assert sum(c["n"] % 2 for c in rows) == 4
        assert sum(c["n"] for c in rows) == TOTAL[kind]
        for half in (rows[:4], rows[4:]):
            assert {c["key"][0] for c in half} == set("WSAD")
            assert sum(c["n"] for c in half) == TOTAL[kind]//2
        if kind == "retain":
            assert {c["key"] for c in rows if len(c["key"]) == 1} == set("WSAD")
            mixed = [c["key"] for c in rows if c["key"] in COMMANDS]
            assert sorted(k[0] for k in mixed) == sorted("WSAD")
            assert sorted(k[1] for k in mixed) == sorted("QQEE")
        else:
            assert {c["key"] for c in rows} == set(COMMANDS)
        for c in rows:
            assert c["path"] == "D2" and c["split"] == "train" and c["stratum"] == kind
            assert c["scene"] == scene_id(c) and c["scene"] not in previous
            assert c["tail"] == 300 and c["gen2_terminal"] == "angular135"
            assert c["gen2_walk_support"] == "gravity"
            assert all(c[k] is True for k in ("gen2_stage_two", "gen2_stage_three",
                       "gen2_diagonal_catch", "gen2_ideal", "arm_diagnostics", "reflect_current"))
            assert not {"train_block", "robust", "ablate", "correction", "gen2_screen", "cmd",
                        "gen2_carry", "gen2_first", "dynamic", "gen2_probe", "analysis_only",
                        "gen2_dynamic_support", "promote", "branch", "epoch", "mu"}.intersection(c)
            if kind == "retain":
                assert "gen2_surface" not in c and criteria(c) == FLAT
                assert c["tail"]-criteria(c).tail == 80
            else:
                assert criteria(c) == RANDOM
        if kind != "retain":
            uniform = sum(c["n"]+c["tail"] for c in rows
                          if c["gen2_surface"]["before"] == c["gen2_surface"]["after"])
            assert 2*uniform == TOTAL[kind]+2400
            for i, count in ((0, 4), (4, 2), (6, 2)):
                ticks = sum(c["n"]+c["tail"] for c in rows[i:i+count])
                assert ticks*8 == (TOTAL[kind]+2400)*count


@pytest.mark.parametrize("kind", TOTAL)
def test_commands_reversals_and_nominal_first_dwell(kind):
    for epoch in range(12):
        flips = Counter()
        for c in practice.materialize(kind, seed=226101, epoch=epoch):
            n = c["n"]
            u = commanded(c, n)
            assert np.array_equal(u[0], command(c["key"]))
            assert u[:-1].any(axis=1).all() and not u[n].any()
            if kind in ("friction_reverse", "edge"):
                (tick, target), = c["switch"]
                assert 80 <= tick <= 300 and 80 <= n-tick <= 300
                assert np.array_equal(u[tick-1], u[0]) and np.array_equal(u[tick], target)
                axis = np.flatnonzero(u[tick] != u[0]).item()
                assert u[tick, axis] == -u[0, axis] != 0.
                flips[axis, np.sign(u[0, axis])] += 1
            else:
                assert "switch" not in c and 350 <= n <= 500
                tick = n
            if "gen2_surface" in c:
                normal, offset, mu = surface(c)
                if mu[0] != mu[1]:
                    # Check the chord analytically before the first dwell ends.
                    vx, vy, yaw = u[0]
                    angle = yaw * .01 * min(tick-1, 350)
                    end = complex(vx, vy) * (np.exp(1j*angle)-1) / (1j*yaw)
                    assert 0. < offset < normal @ [end.real, end.imag]
        if kind in ("friction_reverse", "edge"):
            assert flips == {(axis, sign): 2 if axis == 2 else 1
                             for axis in (0, 1, 2) for sign in (-1, 1)}


@pytest.mark.parametrize("kind", ("friction", "friction_reverse", "edge", "carry-G", "carry-H"))
def test_two_of_each_material_treatment_and_four_two_two_sampling(kind):
    for epoch in range(16):
        pairs = practice.materials(226102, epoch, kind)
        assert len(pairs) == 8
        assert Counter((a == b, a < .8) for a, b in pairs) == {
            (uniform, low): 2 for uniform in (False, True) for low in (False, True)}
        for i, (a, b) in enumerate(pairs):
            assert all(.65 <= v <= .95 and v != .8 for v in (a, b))
            if kind == "edge":
                assert {a, b} <= {.65, .95}
            elif i < 4:
                assert all(v < .744 or v > .856 for v in (a, b))
            elif i < 6:
                assert all(.744 <= v <= .856 for v in (a, b))
            if a != b:
                assert min(a, b) < .8 < max(a, b)
                if i not in (4, 5):
                    assert abs(a-b) >= .20


@pytest.mark.parametrize("kind", TOTAL)
def test_reject_known_scene_and_change_of_epoch_or_seed(kind):
    def scenes(seed, epoch):
        return {r["scene"] for r in practice.materialize(kind, seed=seed, epoch=epoch)}

    first = scenes(226101, 0)
    assert first != scenes(226101, 1) and first != scenes(226102, 0)
    with pytest.raises(ValueError, match="exposed"):
        practice.materialize(kind, seed=226101, epoch=0, exposed=first)


@pytest.mark.parametrize("epoch", (0, 1, 12))
def test_retention_extension_cannot_repeat_a_mirrored_drive(epoch):
    def draws(offset):
        return practice.materialize("retain", seed=226101, epoch=3*epoch+offset)

    base = draws(0)
    for offset in (1, 2):
        group = base + draws(offset)[:4]
        assert len({c["scene"] for c in group}) == len({c["n"] for c in group}) == 12
        assert sum(2*(c["n"]+c["tail"]) for c in group) == 17280


@pytest.mark.parametrize("kind,seed,epoch", [
    ("load", 1, 0), ("friction", 0, False), ("retain", True, 0),
    ("edge", 0, -1), ("friction_reverse", -1, 1), ("retain", 2.5, 1)])
def test_invalid_inputs(kind, seed, epoch):
    with pytest.raises(ValueError):
        practice.materialize(kind, seed=seed, epoch=epoch)
