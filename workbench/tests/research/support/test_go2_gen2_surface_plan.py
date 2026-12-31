"""Stage-three pre-registration tests without simulation or held-out inputs."""
from collections import Counter
from math import hypot

import numpy as np
import pytest

from workbench.research.experiments.go2_compound_matrix import velocity
from workbench.research.experiments.go2_gen2_surface import surface
from workbench.research.experiments.go2_robust_factor_design import COMMANDS
from workbench.research.support.go2_gen2_stage_two_development import scene_id
from workbench.research.support.go2_gen2_surface_plan import mirror, surface_for


def sample(key="WQ", index=0, **changes):
    args = dict(seed=17, split="unit", stratum="friction", first_ticks=420, key=key, index=index)
    return surface_for(**(args | changes))


def mode(spec):
    a, b = spec["before"], spec["after"]
    if a == b:
        return "low" if a < .8 else "high"
    return "up" if a < b else "down"


@pytest.mark.parametrize("seed", range(8))
def test_balance_per_plant_and_direction(seed):
    kinds = ("low", "high", "up", "down")
    by_key = {k: Counter() for k in COMMANDS}
    endpoints = []
    for index in range(4):
        counts = Counter()
        for key in COMMANDS:
            spec = sample(key, index, seed=seed)
            assert set(spec) == {"normal", "offset_m", "before", "after"}
            _, _, pair = surface(dict(path="D2", arm_diagnostics=True, gen2_surface=spec))
            a, b = pair
            assert all(.65 <= mu <= .95 and mu != .8 for mu in pair)
            assert a == b or abs(a-b) >= .20
            endpoints.extend(pair)
            counts[mode(spec)] += 1
            by_key[key][mode(spec)] += 1
        assert counts == {kind: 2 for kind in kinds}
    assert all(row == Counter(kinds) for row in by_key.values())
    assert min(endpoints) == .65 and max(endpoints) == .95


def test_reproducible_separate_streams_and_no_reflected_duplicates():
    seen = set()
    for args in ({}, dict(seed=18), dict(split="other"), dict(stratum="carried")):
        for index in range(4):
            for key in COMMANDS:
                spec = sample(key, index, **args)
                assert spec == sample(key, index, **args)
                case = dict(key=key, n=420, path="D2", arm_diagnostics=True, gen2_surface=spec)
                opposite = key.translate(str.maketrans("ADQE", "DAEQ"))
                reflected = dict(case, key=opposite, gen2_surface=mirror(spec))
                assert mirror(reflected["gen2_surface"]) == spec
                pin = scene_id(case)
                assert pin == scene_id(reflected) and pin not in seen
                seen.add(pin)
    assert len(seen) == 128


@pytest.mark.parametrize("ticks", [80, 81, 115, 200, 300, 350, 493, 900])
def test_plane_follows_rotating_body_velocity(ticks):
    for key in COMMANDS:
        vx, vy, yaw = velocity(key)
        # Independent integration of the commanded velocity at tick midpoints.
        a = yaw*(np.arange(min(ticks, 350)) + .5)*.01
        d = np.array([vx*np.cos(a) - vy*np.sin(a), vx*np.sin(a) + vy*np.cos(a)]).sum(1)*.01
        for index in range(4):
            spec = sample(key, index, first_ticks=ticks)
            long = sample(key, index)
            assert (spec["before"], spec["after"]) == (long["before"], long["after"])
            if spec["before"] == spec["after"]:
                continue
            length = hypot(*d)
            np.testing.assert_allclose(spec["normal"], d/length, atol=1e-12, rtol=0)
            x, y = map(abs, spec["normal"])
            assert .280*x + .194*y < spec["offset_m"] < length


@pytest.mark.parametrize("invalid", [
    dict(key="W"), dict(index=-1), dict(index=4), dict(index=True), dict(seed=False),
    dict(split=""), dict(stratum=" "), dict(first_ticks=79), dict(first_ticks=300.5),
    dict(first_ticks=301), dict(first_ticks=349),
])
def test_reject_invalid_assignment(invalid):
    with pytest.raises(ValueError):
        sample(**invalid)
