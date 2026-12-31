"""Stage-four timing checks with synthetic registrations, no physical credit."""
from hashlib import sha256

import numpy as np
import pytest

from workbench.research.experiments.go2_gen2_actor import save, SHAPE
from workbench.research.experiments.go2_gen2_credit_clock import contract, training_reward, verify_impact_update
from workbench.research.experiments.go2_gen2_run import initialize
from workbench.research.experiments.go2_gen2_impact_credit import GROUPS, FIRST_PARENT
from workbench.research.support.go2_gen2_impact_schedule import SEEDS, practice, paired_update, split_floor
from workbench.research.support.go2_gen2_impact_arm import arm_path, impact_start


def registrations(seed, group):
    result = {}
    for slot, d in enumerate(practice(seed)):
        if d.group != group or not d.region:
            continue
        event = dict(region=d.region, link="base", point_local_m=[.01,0.,0.],
                     outward_local=[1.,0.,0.], start=d.release-4 if group=="brake" else 100,
                     requested_ticks=d.width, impulse_ns=d.impulse_ns, direction_world=list(d.vector))
        reg = dict(gen2_impacts=dict(stage=4, trace_substeps=True, events=[event]))
        if group == "edge":
            reg["gen2_surface"] = split_floor(seed, 0, slot)
        if group == "arm":
            q = arm_path(d, len(result), 0, SEEDS.index(seed))
            event["start"] = impact_start(q, d.width)
            ok = dict(accepted=True)
            reg.update(arm_certificate=ok, gen2_probe=dict(q=q.tolist(), half_ticks=len(q)//2,
                       target_sha256=sha256(q.tobytes()).hexdigest(), sim_samples=ok,
                       legacy_segment=ok, pilot_tickwise=ok, body_floor_min_mm=[31., 42.],
                       pulse_tick=None, trace_substeps=False))
        result[d.point_seed] = reg
    return result


def test_arm_rejects_idle_and_swapped_paths(tmp_path):
    seed = SEEDS[0]
    paths = parents(tmp_path, seed, GROUPS.index("arm"))
    reg = registrations(seed, "arm")
    _, dr = paired_update(seed, 0, "arm", paths, reg).values()
    dr[0]["gen2_impacts"]["events"][0]["start"] = 1
    with pytest.raises(ValueError, match="moving impact"):
        verify_impact_update(dr)
    first, second, *_ = reg.values()
    first["gen2_probe"] = second["gen2_probe"]
    with pytest.raises(ValueError, match="arm draw"):
        paired_update(seed, 0, "arm", paths, reg)


def parents(tmp_path, seed, index):
    paths = {}
    for tag in ("nom", "dr"):
        source = (tag if index else "dr")+str(seed)
        path = tmp_path/f"{source}-v{FIRST_PARENT+index}.npz"
        if not path.exists():
            save(path, np.zeros(SHAPE), np.ones(SHAPE), FIRST_PARENT+index)
        paths[tag+str(seed)] = path
    return paths


@pytest.mark.parametrize("seed", SEEDS)
def test_matched_updates(tmp_path, seed):
    budget = 0
    noise = set()
    for i, group in enumerate(GROUPS):
        paths = parents(tmp_path, seed, i)
        reg = registrations(seed, group)
        nom, dr = paired_update(seed, 0, group, paths, reg).values()
        assert len(nom) == len(dr) == (24 if i < 4 else 28)
        for branch in (nom, dr):
            folder = tmp_path/(group+branch[0]["branch"])
            folder.mkdir()
            version, _ = initialize(branch, folder, paths[branch[0]["branch"]])
            assert version == FIRST_PARENT+i
            verify_impact_update(branch)
        for a,b in zip(nom, dr, strict=True):
            assert {k:v for k,v in a["robust"].items() if k not in ("sha256", "path")} == {
                k:v for k,v in b["robust"].items() if k not in ("sha256", "path")}
            assert (a["key"],a["n"],a["tail"]) == (b["key"],b["n"],b["tail"])
            assert contract(a).name == "flat"
            assert ("gen2_impacts" in b) == (group != "retain")
            if group == "retain":
                assert contract(b).name == "flat"
            noise.add(a["robust"]["noise"])
        assert sum(c["n"]+c["tail"] for c in dr[:-8]) == nom[0]["train_budget"]
        assert [c["scene"] for c in dr[:8]] == [c["scene"] for c in dr[-8:]]
        budget += nom[0]["train_budget"]
        with pytest.raises(ValueError, match="previously exposed"):
            paired_update(seed, 0, group, paths, reg, exposed=[dr[0]["scene"]])
    assert budget == 76800 and len(noise) == 52+24


def test_nominal_tail_cannot_rescue_late_stand(tmp_path):
    seed = SEEDS[0]
    paths = parents(tmp_path, seed, 0)
    reg = registrations(seed, "isolated")
    nom, dr = paired_update(seed, 0, "isolated", paths, reg).values()
    c = nom[0]
    with pytest.raises(ValueError):
        contract(dict(c, gen2_impacts=dr[0]["gen2_impacts"]))
    with pytest.raises(ValueError):
        contract(dict(c, branch=dr[0]["branch"], train_parent=dr[0]["train_parent"]))
    with pytest.raises(ValueError, match="registrations"):
        paired_update(seed, 0, "isolated", paths, {})
    with pytest.raises(ValueError, match="budget"):
        verify_impact_update(dr[:-2])
    dr[-1]["gen2_impacts"]["events"][0]["start"] += 1
    with pytest.raises(ValueError, match="signed"):
        verify_impact_update(dr)
    dr[-2]["gen2_impacts"]["events"][0]["start"] += 1
    with pytest.raises(ValueError, match="reserve"):
        verify_impact_update(dr)
    n = c["n"]
    rows = np.zeros((n+301,59))
    rows[:,0] = np.arange(n+301)
    from workbench.research.experiments.go2_compound_matrix import velocity
    rows[:n,56:] = velocity(c["key"])
    rows[n+201:,9] = 1.
    def score():
        return training_reward(c, rows, np.full((n+301,4), .2), np.zeros((n+300,50)),
                               np.full(n+300, "walk"), "", False)
    late = score()
    rows[n+141:,9] = 1.
    valid = score()
    assert len(valid) == n+300 and valid[n+219] > late[n+219]
    rows[n+243,9] = 0
    guarded = score()
    assert guarded[n+242] == -18.
    np.testing.assert_array_equal(guarded[:n+220], valid[:n+220])


def test_moving_impact_readback(tmp_path):
    from workbench.research.analysis.go2_gen2_impact_reward import arm_prefix
    from workbench.research.experiments.go2_gen2_impact_credit import ImpactCredit

    seed = SEEDS[0]
    _, dr = paired_update(seed, 0, "arm", parents(tmp_path, seed, 3), registrations(seed, "arm")).values()
    c = dr[8]
    clock = ImpactCredit.planned(c)
    q = np.asarray(c["gen2_probe"]["q"])
    for steps in (clock.onset, clock.onset+1, clock.release+300):
        target = q[np.minimum(np.arange(steps), len(q)-1)]
        actual = np.repeat(target, [1,1,5,5], axis=1)
        z = dict(arm_target=target, arm_measured=actual, arm_tracking_ok=True, domain_contacts=[],
                 g2_motion=np.column_stack([np.arange(steps), np.ones((steps,2))]))
        report = arm_prefix(c, z, clock, steps)
        if steps == clock.onset:
            assert report is None
            continue
        assert report["following_ticks"] == [min(steps, clock.deadline-50)-clock.onset]*4
        z["g2_motion"][clock.onset,1] = 0
        with pytest.raises(ValueError, match="no measured"):
            arm_prefix(c, z, clock, steps)
        z["g2_motion"][clock.onset,1] = 1
        actual[clock.onset,0] += .002
        with pytest.raises(ValueError, match="arm tracking"):
            arm_prefix(c, z, clock, steps)
        actual[clock.onset,0] = actual[clock.onset-1,0]
        if steps == clock.onset+1:
            with pytest.raises(ValueError, match="no measured"):
                arm_prefix(c, z, clock, steps)


def test_material_bound_to_draw_and_measured_world_position(tmp_path):
    from workbench.research.analysis.go2_gen2_impact_reward import ground_prefix
    from workbench.research.experiments.go2_compound_matrix import velocity

    seed = SEEDS[0]
    reg = registrations(seed, "edge")
    paths = parents(tmp_path, seed, GROUPS.index("edge"))
    nom, dr = paired_update(seed, 0, "edge", paths, reg).values()
    c = dr[0]
    spec = c["gen2_surface"]
    rows = np.zeros((4,59))
    rows[:,0] = np.arange(4)
    rows[:,56:] = velocity(c["key"])
    rows[0,45:56:3] = [.1, -.1, .1, -.1]
    rows[1:,45:56:3] = [-.1, 0., -.1, .1]
    rows[1:,10:14] = [[50.,0.,0.,60.], [0.,40.,55.,0.], [60.,0.,0.,50.]]
    force = np.zeros((3,4,3))
    force[:,:,2] = rows[1:,10:14]
    trace = dict(rows=rows, mu=np.full(4,.8))
    assert ground_prefix(nom[0], trace, 3) is None
    trace.update(gen2_reaction=force, gen2_material=np.where(rows[:-1,45:56:3]>=0,
                                                           spec["after"], spec["before"]))
    assert ground_prefix(c, trace, 3) == dict(reached=True, simultaneous_ticks=3)
    with pytest.raises(ValueError, match="unexpected split"):
        ground_prefix(nom[0], trace, 3)
    for name in ("gen2_reaction", "gen2_material"):
        with pytest.raises(ValueError, match="different split"):
            ground_prefix(c, dict(trace, **{name:np.roll(trace[name], 1, axis=0)}), 3)
    rows[2,56:] = 0
    with pytest.raises(ValueError, match="command"):
        ground_prefix(c, trace, 3)
    swapped = next(iter(reg.values()))["gen2_surface"]
    swapped["before"], swapped["after"] = swapped["after"], swapped["before"]
    with pytest.raises(ValueError, match="registered split"):
        paired_update(seed, 0, "edge", paths, reg)
    del dr[0]["gen2_surface"]
    with pytest.raises(ValueError, match="split floor"):
        verify_impact_update(dr)


def test_independent_replay_requires_complete_registered_update(tmp_path):
    from workbench.research.analysis.go2_gen2_train import _registered_update
    from workbench.research.support.go2_gen2_stage_two_dispatch import GPUS

    seed = SEEDS[1]
    plans = paired_update(seed, 0, "edge", parents(tmp_path,seed,5), registrations(seed,"edge"))
    for gpu in GPUS:
        for cases in plans.values():
            assert _registered_update(cases, gpu)
            with pytest.raises(ValueError, match="budget"):
                _registered_update(cases[:-2], gpu)
        shifted = [dict(c) for c in plans["dr"+str(seed)]]
        del shifted[0]["gen2_impacts"]
        with pytest.raises(ValueError, match="impact branch"):
            _registered_update(shifted, gpu)


def test_signed_exposure_does_not_count_reserves_twice(tmp_path):
    from workbench.research.analysis.go2_gen2_impact_timing import paired_exposure

    seed = SEEDS[0]
    _, dr = paired_update(seed,0,"isolated",parents(tmp_path,seed,0),registrations(seed,"isolated")).values()
    records = {c["name"]:dict(scene=c["scene"], pair_index=c["pair_index"], sign=c["robust"]["sign"],
               delivery=dict(delivered=i not in (0,2,3,16), interrupted=i in (0,16)))
               for i,c in enumerate(dr[:17])}
    result = paired_exposure(dr, records)
    assert result == dict(primary_scenes=8, both=6, one=1, neither=1, reserve_rollouts=1,
                          interrupted=2, training_only=True, promote=False)
    records[dr[0]["name"]]["sign"] = -1
    with pytest.raises(ValueError, match="unmatched"):
        paired_exposure(dr,records)
    del records[dr[0]["name"]]
    with pytest.raises(ValueError, match="incomplete"):
        paired_exposure(dr,records)


def test_impact_reserve_requires_measured_protection_after_force(tmp_path):
    from workbench.research.analysis.go2_compound_score import commanded
    from workbench.research.analysis.go2_gen2_partial_training import prefix_clock
    from workbench.research.support.go2_gen2_exploration import allocation_proof

    seed = SEEDS[0]
    nom, dr = paired_update(seed, 0, "isolated", parents(tmp_path, seed, 0),
                            registrations(seed, "isolated")).values()
    c = dr[0]
    n = c["gen2_impacts"]["events"][0]["start"] + 1
    trial = dict(c, training_limit=c["n"]+c["tail"])
    rows = np.zeros((n+1, 59))
    rows[:, 0] = np.arange(n+1)
    rows[:, 3] = .3
    rows[:, 10:14] = 45.
    rows[:, 56:59] = commanded(c, n)
    rows[-1, 4] = 32.
    writes = np.zeros((n, 19))
    writes[:, 0] = 1
    z = dict(rows=rows, write=writes, stages=np.full(n+1, "cts"), ms=np.zeros((n, 5)),
             fault="body_envelope", boot=True, attempts=[], boundary=np.zeros(3),
             prep=np.zeros(5), source=np.tile([2,0,-1,-1,-1,0,0], (n,1)))
    proof = prefix_clock(z, trial)
    assert proof["status"] == "FAIL" and not proof["promote"]
    with pytest.raises((AssertionError, ValueError, RuntimeError), match="unexplained"):
        prefix_clock(z, dict(nom[0], training_limit=trial["training_limit"]))
    rows[-1, 4] = 0.
    with pytest.raises((AssertionError, ValueError, RuntimeError), match="unexplained"):
        prefix_clock(z, trial)
    assert prefix_clock(dict(z, fault=""), dict(trial, training_limit=n))["status"] == "TRUNCATED"

    records = [dict(name=x["name"], steps=x["n"]+x["tail"], fault="", sha256="test",
                    budget_cut=False) for x in dr[:17]]
    files = {r["name"]+ext:"test" for r in records for ext in (".npz", ".credit.npz")}
    records[0].update(steps=n, fault="body_envelope")
    records[-1].update(steps=trial["training_limit"]-n, budget_cut=True)
    ledger = allocation_proof(dr, records, files, 16, c["train_budget"])
    assert ledger["protected"] == ledger["time_limits"] == 1
    assert ledger["reserve_ticks"] == trial["training_limit"]-n and not ledger["promote"]
    records[0]["steps"] -= 1
    records[-1]["steps"] += 1
    with pytest.raises(ValueError, match="protection"):
        allocation_proof(dr, records, files, 16, c["train_budget"])
