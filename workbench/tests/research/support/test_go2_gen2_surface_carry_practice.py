"""Validate unsigned training plans and their actual geometry, without physics."""
from collections import Counter
from hashlib import sha256
import json

import numpy as np
import pytest

from workbench.research.experiments.go2_gen2_carry import common_plant, commanded_path
from workbench.research.experiments.go2_gen2_surface import surface
from workbench.research.experiments.go2_gen2_surface_rail import rail_path
from workbench.research.experiments.go2_robust_factor_design import COMMANDS
from workbench.research.support import go2_gen2_surface_carry_practice as practice
from workbench.research.support.go2_gen2_stage_two_development import scene_id


@pytest.mark.parametrize("index,mode,limit", [(0, "G", .5), (1, "H", 1.)])
@pytest.mark.parametrize("seed", [0, 45, 226101, 226102])
def test_balanced_drive_mass_and_rail(index, mode, limit, seed):
    pose = np.r_[-.002, np.deg2rad(-90.), np.deg2rad([-10.5, -169.5])/5]
    for epoch in range(4):
        plans = practice.allocations(index, seed=seed, epoch=epoch)
        assert plans == practice.allocations(index, seed=seed, epoch=epoch)
        assert {p["key"] for p in plans} == set(COMMANDS)
        assert {p["key"][0] for p in plans[:4]} == set("WSAD")
        assert len({p["span_mm"] for p in plans}) == 8
        assert {20, 65, 100} <= {p["span_mm"] for p in plans}
        mass, = {p["mass_kg"] for p in plans}
        assert 0 < mass <= limit
        if epoch == 0:
            assert mass == limit
        if epoch == 1:
            assert mass > limit/2
        if epoch == 2:
            assert .45*limit <= mass <= limit/2
        ns = [p["drive"]["n"] for p in plans]
        assert sum(ns) == 3960 and min(ns) >= 470 and max(ns) <= 517
        assert len({n//2 % 24 for n in ns}) == 8 and sum(n%2 for n in ns) == 4
        assert [sum(ns[i:i+2]) for i in range(0, 8, 2)] == [990]*4
        shapes = Counter()
        uniform_ticks = 0
        for i, p in enumerate(plans):
            assert p["mode"] == mode and p["split"] == "train"
            drive, span, half = p["drive"], p["span_mm"], p["half_ticks"]
            assert drive["tail"] == 300 and drive["n"]-(2*half+1) >= 20
            spec = drive["gen2_surface"]
            a, b = spec["before"], spec["after"]
            assert .65 <= min(a, b) <= max(a, b) <= .95
            shapes[("low" if a < .8 else "high") if a == b else ("up" if b > a else "down")] += 1
            if a == b:
                uniform_ticks += drive["n"]
            if i < 4:
                assert 65 < span <= 100 and all(not .744 <= mu <= .856 for mu in (a, b))
            elif i < 6:
                assert 60 <= span <= 65 and all(.744 <= mu <= .856 for mu in (a, b))
            else:
                assert 20 <= span <= 100
            q = rail_path(pose, span, half, release=drive["n"])
            assert np.all(q[181+2*half:] == pose)
            speed = np.max(abs(np.diff(q[:, 0])))*100/.149766
            assert .20 <= speed <= .65 + 1.e-12
            if span == 100:
                assert speed == pytest.approx(.65)
        assert shapes == dict(low=2, high=2, up=2, down=2)
        assert uniform_ticks == 1980


def test_two_certified_assemblies_and_scene_exclusion():
    seen = set()
    for index, mode, kg in ((0, "G", .5), (1, "H", 1.)):
        cases = practice.materialize(index, seed=226101, epoch=0, exposed=seen)
        cases = json.loads(json.dumps(cases, allow_nan=False))
        assert len(cases) == 8 and sum(c["n"]+c["tail"] for c in cases)*2 == 12720
        plant = common_plant(cases)
        assert plant["expected"]["mode"] == mode
        assert plant["expected"]["payload"]["mass_kg"] == kg
        for case in cases:
            assert case["scene"] == scene_id(case) and case["scene"] not in seen
            seen.add(case["scene"])
            assert case["name"] == f"train3-carry-{mode}-226101-0-{case['key']}"
            assert case["stratum"] == "friction_load_arm" and case["split"] == "train"
            assert case["path"] == "D2" and case["tail"] == 300
            assert not set(case).intersection(("train_block", "robust", "train_parent", "gen2_screen",
                                               "training_limit", "analysis_only", "promote", "ablate"))
            assert all(case[k] is True for k in ("gen2_stage_two", "gen2_stage_three", "gen2_first",
                                                 "gen2_diagonal_catch", "dynamic", "release_arm_servo"))
            surface(case)
            path = commanded_path(case)
            cert = case["gen2_carry"]["certificate"]
            assert cert["path_sha256"] == sha256(path.tobytes()).hexdigest()
            assert cert["continuous_3d_pass"] and min(cert["clearance_margin_mm"]) > 0.
            assert all(cert["rail"]["checks"][k]["accepted"] for k in
                       ("pilot_direct", "pilot_tickwise", "sim_samples", "legacy_segment"))
    with pytest.raises(ValueError, match="exposed"):
        practice.materialize(0, seed=226101, epoch=0, exposed=seen)


@pytest.mark.parametrize("index,seed,epoch", [(True, 0, 0), (-1, 0, 0), (2, 0, 0),
                                               (0, -1, 0), (1, False, 0), (0, 0, -1), (1, 0, 1.)])
def test_invalid_draw(index, seed, epoch):
    with pytest.raises(ValueError):
        practice.materialize(index, seed=seed, epoch=epoch)


def test_bad_exposure_digest():
    with pytest.raises(ValueError):
        practice.materialize(0, seed=1, epoch=0, exposed=["not a scene"])
