"""Validate the optional four-axis training clock independently of a rollout."""
from hashlib import sha256
import json

import numpy as np
import pytest

from workbench.research.experiments import go2_gen2_surface_phase_path as phase
from workbench.research.experiments.go2_gen2_actor import SHAPE, save
from workbench.research.experiments.go2_gen2_carry import commanded_path, common_plant
from workbench.research.experiments.go2_gen2_credit_clock import contract
from workbench.research.experiments.go2_gen2_grip_sweep import SPEED, envelope, full_path
from workbench.research.experiments.go2_gen2_physics import trajectory
from workbench.research.experiments.go2_gen2_run import initialize
from workbench.research.support import go2_gen2_surface_carry_practice as practice
from workbench.research.support.go2_gen2_grip_sweep import sweep
from workbench.research.support.go2_gen2_stage_two_development import COMMANDS, scene_id
from workbench.research.support.go2_gen2_surface_grip_practice import phase_scene_id, timed_path, varied_plans
from workbench.research.support.go2_gen2_surface_schedule import scenes, signed


@pytest.mark.parametrize("seed", [0, 45, 226101, 226102])
def test_arm_variation_preserves_drive_budget_and_phases(seed):
    for epoch in range(6):
        opts = dict(seed=seed, epoch=epoch)
        base = practice.allocations(0, **opts)
        rows = practice.allocations(0, **opts, four_axis=True)
        assert rows == practice.allocations(0, **opts, four_axis=True)
        assert [p["drive"] for p in rows] == [p["drive"] for p in base]
        assert [p["mass_kg"] for p in rows] == [p["mass_kg"] for p in base]
        assert {p["key"] for p in rows} == set(COMMANDS)
        assert sum(p["drive"]["n"]+300 for p in rows)*2 == 12720
        assert sum(p["overlap"] for p in rows) == 4
        for late in (False, True):
            group = [p for p in rows if p["overlap"] == late]
            assert {p["key"][0] for p in group} == set("WSAD")
            assert sum(p["key"][1] == "Q" for p in group) == 2
            assert sum(p["stroke"][1] > 0 for p in group) == 2
            assert all(65 < p["stroke"][0] <= 100 for p in group[:2])
            assert 60 <= group[2]["stroke"][0] <= 65
            assert 20 <= group[3]["stroke"][0] <= 100
        speeds = []
        for p in rows:
            n, h = p["drive"]["n"], p["half_ticks"]
            q = sweep(h, *p["stroke"])
            limits = envelope(q)
            assert min(limits["speed_fraction"]) >= .2
            assert max(limits["speed_fraction"]) <= .65
            path, timing = timed_path(q, n, p["overlap"])
            original = full_path(q, n)
            assert len(path) == n+481
            if not p["overlap"]:
                assert not timing and np.array_equal(path, original)
                continue
            stamp = timing["gen2_brake_sweep"]
            assert stamp["source_sha256"] == sha256(original.tobytes()).hexdigest()
            assert stamp["path_sha256"] == sha256(path.tobytes()).hexdigest()
            assert stamp["last"]-n == h//2 and stamp["release"] == n
            assert stamp["last"] < n+200
            assert np.array_equal(path[181+stamp["start"]:182+stamp["last"]], q)
            assert np.all(path[181+stamp["last"]:] == q[0])
            # Four nonzero commands at the final moving and first brake samples.
            v = abs(np.diff(path, axis=0))*100/SPEED
            assert np.all(v[179+n:182+n] > .19)
            speeds.append(v[180+n].max())
        assert .6499 < max(speeds) <= .65


def test_seeds_overlap_complementary_commands():
    sets = []
    for seed in (226101, 226102):
        plans = practice.allocations(0, seed=seed, epoch=0, four_axis=True)
        sets.append({p["key"] for p in plans if p["overlap"]})
    assert not sets[0].intersection(sets[1])
    assert sets[0] | sets[1] == set(COMMANDS)


@pytest.mark.parametrize("index,flag", [(1, True), (0, 1), (0, None)])
def test_only_opted_in_gripper_sees_four_axes(index, flag):
    with pytest.raises(ValueError, match="gripper"):
        practice.materialize(index, seed=226101, epoch=0, four_axis=flag)


def test_varied_release_keeps_material_budgets_and_uses_eight_return_phases():
    slots, late, nominals = set(), {}, set()
    for seed in (226101, 226102):
        original = practice.allocations(0, seed=seed, epoch=0, four_axis=True)
        rows = varied_plans(seed)
        times = [p["drive"]["n"] for p in rows]
        assert [x+y for x, y in zip(times[::2], times[1::2])] == [990]*4
        assert sum(t % 2 for t in times) == 4
        uniform = [p["drive"]["n"] for p in rows if
                   p["drive"]["gen2_surface"]["before"] == p["drive"]["gen2_surface"]["after"]]
        assert sum(uniform) == 1980
        for old, p in zip(original, rows, strict=True):
            n, h = p["drive"]["n"], p["half_ticks"]
            assert p == dict(old, post_ticks=p["post_ticks"], drive=dict(old["drive"], n=n))
            assert n != old["drive"]["n"]
            slots.add(n//2 % 24)
            nominals.add(scene_id(dict(key=p["key"], n=n)))
            q = sweep(h, *p["stroke"])
            full, timing = timed_path(q, n, p["overlap"], post_ticks=p["post_ticks"])
            if not p["overlap"]:
                assert not timing and np.array_equal(full, full_path(q, n))
                continue
            stamp = timing["gen2_brake_sweep"]
            assert stamp["profile"] == "phase790"
            assert stamp["last"]-n == p["post_ticks"] == stamp["post_ticks"]
            assert stamp["start"]+h < n < stamp["last"] < n+200
            late[p["key"]] = (n-stamp["start"])/h
            speed = abs(np.diff(full[180+n:205+n], axis=0))*100 / SPEED
            assert speed.shape == (24, 4) and .19 < speed.min() <= speed.max() <= .65
    assert len(slots) == len(nominals) == 16
    assert set(late) == set(COMMANDS)
    assert len(set(late.values())) == 8 and 1.5 not in late.values()
    assert min(late.values()) < 1.3 and max(late.values()) > 1.6


def test_varied_timing_is_explicit_and_rejects_exposed_nominals():
    for extra in (dict(four_axis=False), dict(epoch=1), dict(phase_varied=1)):
        opts = dict(four_axis=True, phase_varied=True) | extra
        with pytest.raises(ValueError, match="phase variation"):
            scenes(226101, 2, **opts)
    nominal = scene_id(dict(key="WQ", n=514))
    with pytest.raises(ValueError, match="exposed"):
        scenes(226101, 2, exposed={nominal}, four_axis=True, phase_varied=True)


@pytest.mark.parametrize("varied", [False, True])
def test_two_physical_draws_bind_clearance_and_stop_clock(tmp_path, varied):
    seen = set()
    check_plant = phase.common_plant if varied else common_plant
    identity = phase_scene_id if varied else scene_id
    full_clock = phase.commanded_path if varied else commanded_path
    arm_clock = phase.trajectory if varied else trajectory
    for seed in (226101, 226102):
        rows = scenes(seed, 2, exposed=seen, four_axis=True, phase_varied=varied)
        rows = json.loads(json.dumps(rows, allow_nan=False))
        plant = check_plant(rows)
        assert plant["expected"]["mode"] == "G"
        assert plant["expected"]["payload"]["mass_kg"] == .5
        for c in rows:
            assert c["scene"] == identity(c) and c["scene"] not in seen
            seen.add(c["scene"])
            assert c["split"] == "train" and c["gen2_grip_sweep"]
            assert not {"analysis_only", "promote", "gen2_screen", "train_block",
                        "gen2_surface_field", "robust"}.intersection(c)
            probe = c["gen2_probe"]
            assert all(probe[k]["accepted"] for k in ("pilot_tickwise", "sim_samples", "legacy_segment"))
            assert min(probe["body_floor_min_mm"]) > 20
            assert probe["legacy_segment"]["minimum_margin_m"] > 0
            full = full_clock(c)
            cert = c["gen2_carry"]["certificate"]
            assert cert["path_samples"] == len(full) == c["n"]+481
            assert cert["path_sha256"] == sha256(full.tobytes()).hexdigest()
            targets = arm_clock(c)
            assert np.array_equal(targets, full[181:181+len(targets)])
            assert (len(targets) > c["n"]) == ("gen2_brake_sweep" in c)
            if "gen2_brake_sweep" in c:
                stamp = c["gen2_brake_sweep"]
                assert ("profile" in stamp) == varied
                if varied:
                    with pytest.raises(ValueError):
                        commanded_path(c)
                    for change in (dict(profile="other"), dict(post_ticks=stamp["post_ticks"]+1),
                                   dict(post_ticks=float(stamp["post_ticks"])), dict(start=0),
                                   dict(source_sha256="0"*64), dict(path_sha256="0"*64)):
                        with pytest.raises(ValueError):
                            full_clock(dict(c, gen2_brake_sweep=stamp | change))
                    with pytest.raises(ValueError):
                        full_clock(dict(c, seed=226103))
                    with pytest.raises(ValueError):
                        full_clock(dict(c, gen2_carry=dict(c["gen2_carry"],
                                                           certificate=dict(cert, path_sha256="0"*64))))

        folder = tmp_path/str(seed)
        folder.mkdir()
        paths = {tag: folder/f"{tag}-v11.npz" for tag in (f"nom{seed}", f"dr{seed}")}
        for path in paths.values():
            save(path, np.zeros(SHAPE), np.ones(SHAPE), 11)
        if varied:
            with pytest.raises(ValueError):
                signed(rows, seed, 2, paths)
        paired = signed(rows, seed, 2, paths, phase_varied=varied)
        nominal, random = paired[f"nom{seed}"], paired[f"dr{seed}"]
        assert len(nominal) == len(random) == 24
        for x, y in zip(nominal, random, strict=True):
            assert contract(x).name == "flat" and contract(y).name == "random"
            assert x["n"] == y["n"] and x["key"] == y["key"] and x["robust"] == y["robust"]
            assert not {"gen2_grip_sweep", "gen2_brake_sweep", "gen2_probe", "gen2_carry"}.intersection(x)
        initialize(random, folder, paths[f"dr{seed}"])
        assert check_plant(random)["expected"] == plant["expected"]
        for row in random:
            prefix = dict(row, boot=True, training_limit=143)
            assert np.array_equal(full_clock(prefix), full_clock(row))
    assert len(seen) == 16
