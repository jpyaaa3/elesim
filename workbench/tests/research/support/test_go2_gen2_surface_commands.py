"""Pre-registration and motion-window checks. No physical outcomes."""
from collections import Counter
import json

import numpy as np
import pytest

from workbench.research.analysis.go2_compound_score import commanded
from workbench.research.analysis.go2_gen2_panels import STRATA as PANEL_STRATA
from workbench.research.analysis.go2_robust_acceptance_trials import movement
from workbench.research.experiments.go2_compound_matrix import velocity
from workbench.research.experiments.go2_robust_factor_design import COMMANDS
from workbench.research.support.go2_gen2_criteria import RANDOM, criteria
from workbench.research.support.go2_gen2_stage_two_development import scene_id
from workbench.research.support.go2_gen2_surface_commands import STRATA, case_for, command_for
from workbench.research.support.go2_gen2_surface_plan import surface_for


def _batch(stratum, index, seed=37, split="unit"):
    return [dict(seed=seed, split=split, stratum=stratum, index=index, key=k) for k in COMMANDS]


def _clock(ticks):
    # One 24-step cycle at 50 Hz spans 48 physical samples.
    assert len(ticks) == len({n % 48 for n in ticks}) == 32
    assert {n//2 % 24 for n in ticks} == set(range(24))
    for i in range(0, 32, 8):
        assert sum(n % 2 for n in ticks[i:i+8]) == 4


@pytest.mark.parametrize("seed", range(5))
def test_stage_three_commands_and_releases(seed):
    assert STRATA == PANEL_STRATA[3]
    for stratum in STRATA:
        by_key = {k: [] for k in COMMANDS}
        for i in range(4):
            reversed_axes = Counter()
            for args in _batch(stratum, i, seed):
                case = command_for(**args)
                k, n = case["key"], case["n"]
                by_key[k].append(case)
                if stratum != "friction_reverse":
                    assert "switch" not in case
                    if stratum == "friction_load_arm":
                        assert 470 <= n <= 517
                    else:
                        assert 350 <= n <= 500
                    continue
                (at, target), = case["switch"]
                assert 80 <= at <= 300 and 80 <= n-at <= 300
                initial = velocity(k)
                flipped = np.flatnonzero(initial != target)
                assert len(flipped) == 1
                axis = flipped.item()
                assert target[axis] == -initial[axis] != 0.
                reversed_axes[axis, np.sign(initial[axis])] += 1
            if stratum == "friction_reverse":
                assert reversed_axes == {(axis, sign): (2 if axis == 2 else 1)
                                         for axis in (0, 1, 2) for sign in (-1, 1)}
        ordered = [x for group in zip(*by_key.values(), strict=True) for x in group]
        _clock([c["n"] for c in ordered])
        if stratum == "friction_reverse":
            _clock([c["switch"][0][0] for c in ordered])
            for key, cases in by_key.items():
                assert sum(c["switch"][0][1][2] != velocity(key)[2] for c in cases) == 2
                first = [c["switch"][0][0] for c in cases]
                second = [c["n"]-c["switch"][0][0] for c in cases]
                for durations in (first, second):
                    assert {min(3, (ticks-80)//55) for ticks in durations} == set(range(4))


def test_reproducible_material_binding_and_independent_drive_inputs():
    seen = set()
    for seed, split in ((37, "unit-A"), (37, "unit-B"), (38, "unit-A")):
        for stratum in STRATA:
            for i in range(4):
                for args in _batch(stratum, i, seed, split):
                    c = case_for(**args)
                    assert c == json.loads(json.dumps(case_for(**args), allow_nan=False))
                    first = c["switch"][0][0] if "switch" in c else c["n"]
                    assert c["gen2_surface"] == surface_for(**args, first_ticks=first)
                    assert criteria(c) == RANDOM and c["tail"] == 300
                    assert scene_id(c) not in seen
                    seen.add(scene_id(c))
    assert len(seen) == 3*96


@pytest.mark.parametrize("stratum", STRATA)
def test_scorer_uses_whole_constant_command_windows(stratum):
    # Analytic motion at the requested twist, used only to verify time slicing.
    for args in _batch(stratum, 0):
        case = case_for(**args)
        n = case["n"]
        u = commanded(case, n)
        np.testing.assert_array_equal(u[0], velocity(case["key"]))
        assert not u[n].any() and u[:n].any(axis=1).all()
        edges = [(150, 350)]
        if "switch" in case:
            (tick, after), = case["switch"]
            np.testing.assert_array_equal(u[tick-1], u[0])
            np.testing.assert_array_equal(u[tick], after)
            edges = [(tick-50, tick), (n-50, n)]
        rows = np.zeros((n+1, 59))
        yaw = np.r_[0., np.cumsum(u[:-1, 2]*.01)]
        rows[:, 6] = np.rad2deg(yaw)
        angle = .5*(yaw[:-1] + yaw[1:])
        xy = (u[:-1, 0] + 1j*u[:-1, 1])*np.exp(1j*angle)
        rows[1:, 1:3] = .01*np.cumsum(np.column_stack((xy.real, xy.imag)), axis=0)
        ready = np.arange(n+1) == 0
        stats, events = movement(rows, case, ready, rules=criteria(case))
        assert not events
        assert [(w["start"], w["end"]) for w in stats["windows"]] == edges


@pytest.mark.parametrize("bad", [
    dict(seed=True), dict(split=" "), dict(index=False), dict(index=4),
    dict(index=-1), dict(key="W"), dict(stratum="load_arm"),
])
def test_invalid_inputs_cannot_generate_a_schedule(bad):
    with pytest.raises(ValueError, match="drive assignment"):
        command_for(**(_batch("friction", 0)[0] | bad))
