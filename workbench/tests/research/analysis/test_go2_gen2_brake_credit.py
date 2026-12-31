from copy import deepcopy

import numpy as np
import pytest

from workbench.research.analysis.go2_gen2_brake_credit import (
    FIXED, SHAPE, _options, _weights, authority, verify_plans,
)
from workbench.research.experiments.go2_gen2_surface_roles import V9
from workbench.research.support.go2_gen2_brake_practice import allocations
from workbench.research.support.go2_gen2_loaded_schedule import materialize
from workbench.research.support.go2_gen2_stage_two_development import scene_id


def plans():
    result = {}
    for seed in (226101, 226102):
        parents = {t:(t, dict(branch=t, sha256=h, updates=9)) for t,h in V9.items()
                   if t.endswith(str(seed))}
        plant = dict(expected=dict(model_sha256="a"*64, mode="H", payload=dict(mass_kg=.5)))
        cases = [dict(key=r["key"], n=r["n"], tail=300, path="D2", gen2_brake_only=True,
                      gen2_stage_two=True, gen2_terminal="angular135", arm_diagnostics=True,
                      gen2_probe=dict(q=[[0.]*4]), gen2_carry=plant, dynamic=True,
                      gen2_dynamic_support="carriage") for r in allocations(seed)]
        result.update(materialize(cases, seed, parents))
    for rows in result.values():
        for r in rows:
            r["scene"] = scene_id(r)
            r["robust"]["brake_only"] = True
    return result


def test_fresh_scenes_exclude_reserves_reflections_and_previous_inputs():
    runs = plans()
    ids = verify_plans(runs, {"a"*64}, V9)
    assert len({i for group in ids.values() for i in group}) == 32
    with pytest.raises(ValueError):
        verify_plans(runs, {ids["dr226101"][0]}, V9)
    with pytest.raises(ValueError):
        verify_plans(runs, set(), V9)
    for i in range(20):
        a, b = (runs["nom"+s][i] for s in ("226101", "226102"))
        b.update(n=a["n"], scene=a["scene"])
    with pytest.raises(ValueError):
        verify_plans(runs, {"a"*64}, V9)


@pytest.mark.parametrize("edit", ["sigma", "sign", "brake_only", "gen2_brake_only", "scene",
                                  "gen2_stage_two", "train_budget", "branch"])
def test_invalid_mate(edit):
    runs = plans()
    x = runs["dr226101"][1]
    target = x["robust"] if edit in x["robust"] else x
    target[edit] = 0
    with pytest.raises(ValueError):
        verify_plans(runs, {"a"*64}, V9)


def test_recompute_signed_decel_draw_and_forbid_cruise_exploration():
    c = dict(n=3, robust=dict(noise=4, sign=-1))
    opt = np.zeros((2, SHAPE[1]+7))
    opt[0, :2] = 2, 1
    opt[1, :5] = 4, 3, -.12*np.random.default_rng([4,3,0]).normal(), 0, .12
    z = dict(rl_options=opt, robust_phase=np.array(["walk"]*3+["decel"]*2))
    _options(c, z)
    for i, j in ((0, 2), (0, 4), (0, 5), (1, 2), (1, 4), (1, 0)):
        b = deepcopy(z)
        b["rl_options"][i, j] += .1
        with pytest.raises(ValueError):
            _options(c, b)


def traces():
    z = dict(write=np.zeros((36,19)), rows=np.zeros((37,59)),
             robust_phase=np.array(["walk"]*5+["decel"]*31), robust_targets=np.zeros((36,50)),
             rl_index=np.zeros((18,7)))
    y = deepcopy(z)
    y["write"][6, 7] = .02
    y["robust_targets"][6, 14] = .001
    y["rows"][7, 30] = .0001
    y["rows"][9, 12] = 9.
    return z, y


def test_odd_release_measures_after_first_even_write():
    x = authority(*traces(), 5)
    assert x["write_tick"] == 6 and x["response_tick"] == 7 and x["first_load_tick"] == 9


@pytest.mark.parametrize("key,index,value", [
    ("write", (4,7), .1), ("rows", (5,10), 1), ("rows", (6,10), 1),
    ("rows", (7,30), 0), ("write", (6,7), 0), ("write", (6,1), 1),
    ("rl_index", (3,3), -1), ("robust_targets", (6,26), .1), ("robust_phase", 6, "place")])
def test_clipped_or_confounded_motor_authority(key, index, value):
    z, y = traces()
    y[key][index] = value
    with pytest.raises(ValueError):
        authority(z, y, 5)


def test_nonbrake_weights_must_be_bit_exact():
    old = (np.zeros(SHAPE), np.zeros(SHAPE), 9)
    child = (np.zeros(SHAPE), np.zeros(SHAPE), 10)
    child[0][3, 0] = .01
    stats = np.zeros((7,4))
    stats[3,0] = 7
    assert _weights(old, child, stats, 7) == .01
    for a in (*child[:2], stats):
        a[0,0] = 1.e-17
        with pytest.raises(ValueError):
            _weights(old, child, stats, 7)
        a[0,0] = 0.
    assert FIXED.sum() == 6


@pytest.mark.parametrize("failure,cut", [(False,False), (True,False), (False,True)])
def test_independent_gradient_includes_unmatched_brake_options(failure, cut):
    from workbench.research.analysis.go2_gen2_brake_credit import _gradient
    from workbench.research.experiments.go2_robust_train import gradient

    before = (np.zeros(SHAPE), np.zeros(SHAPE), 9)
    cases = plans()["dr226101"][:2]
    batch = []
    for i, c in enumerate(cases):
        ticks = c["n"]+c["tail"]-(70 if i and (failure or cut) else 0)
        reward = np.linspace(.03, .05+i*.01, ticks)
        count = 2-i
        options = np.zeros((count, 7+SHAPE[1]))
        options[:, 0] = [460+2*i, 468][:count]
        options[:, 1] = 3
        options[:, 2] = .13*(-1)**i
        options[:, 4] = .12
        options[:, 7] = 1.
        bootstrap = .16 if i and cut else 0.
        returns = np.cumsum(reward[::-1])[::-1][options[:,0].astype(int)]+bootstrap
        batch.append((c,dict(empty=False, reward=reward, bootstrap=bootstrap, options=options,
                             returns=returns, advantage=returns.copy(),
                             failure=np.full(count, bool(i and failure)), timeout=np.full(count, bool(i and cut)))))
    weights, critic, stats = gradient(batch, *before[:2])
    child = (weights, critic, 10)
    _gradient([data for _, data in batch], before, child, stats)
    weights[3, 1] += 1.e-7
    with pytest.raises(AssertionError):
        _gradient([data for _, data in batch], before, child, stats)


@pytest.fixture(params=["dr226101", "nom226102"])
def failed_hold(request):
    import json
    from workbench.research.analysis.go2_compound_score import commanded

    plan = plans()[request.param]
    case = dict(plan[0], training_limit=plan[0]["n"]+300, boot=True)
    release = case["n"]
    entry, hold, n = release+26, release+125, release+130
    rows = np.zeros((n+1, 59))
    rows[:,0], rows[:,3], rows[:,10:14] = np.arange(n+1), .3, 45.
    rows[:,56:] = commanded(case, n)
    rows[n-1,13] = 5.
    phases = np.full(n+1, "zero", dtype="U16")
    phases[:release], phases[entry:hold], phases[hold:n] = "cts", "settle", "hold"
    write = np.zeros((n, 19))
    write[:,0], write[entry:,1] = 1., 1.
    trace = np.zeros((n-entry-1, 39))
    trace[:,0], trace[:,1] = np.arange(entry, n-1), -1
    feedback = np.zeros((n, 52))
    feedback[:,12:16] = rows[:-1,10:14]
    targets = np.zeros((n, 50))
    targets[:,0], targets[:,1] = np.arange(n), write[:,1]
    z = dict(rows=rows, write=write, ms=np.zeros((n, 5)), fault="unloaded_stand", boot=True,
             attempts=[], boundary=np.zeros(3), prep=np.zeros(5), stages=phases,
             source=np.tile([2,0,-1,-1,-1,0,0], (n,1)), terminal_trace=trace,
             robust_targets=targets, robust_feedback=feedback, robust_phase=phases[:-1].copy(),
             stand=np.zeros(12), case=json.dumps(case))
    return plan, case, z, dict(kp=np.full(12, 90.))


def test_verified_hold_loss_remains_a_failure_and_only_spends_missing_ticks(failed_hold):
    from workbench.research.analysis.go2_gen2_brake_credit import _unloaded, _allocation
    from workbench.research.support.go2_gen2_exploration import allocation_proof

    plan, case, z, ref = failed_hold
    loss = _unloaded(case, z, ref)
    assert loss["status"] == "FAIL" and not loss["complete"] and not loss["promote"]
    assert loss["hold_loss"]["trigger_tick"] == len(z["write"])-1
    assert loss["hold_loss"]["loads_n"][-1] == 5.
    records = [dict(name=c["name"], steps=c["n"]+300, sha256="raw", fault="", budget_cut=False)
               for c in plan[:17]]
    records[0].update(steps=loss["ticks"], fault="unloaded_stand")
    records[-1].update(steps=170, budget_cut=True)
    files = {r["name"]+suffix: value for r in records
             for suffix, value in ((".npz", "raw"), (".credit.npz", "credit"))}
    with pytest.raises(ValueError, match="hold interruption"):
        allocation_proof(plan, records, files, 16, 11520)
    with pytest.raises(ValueError):
        _allocation(plan, records, files, {})
    proof = _allocation(plan, records, files, {case["name"]:loss})
    assert proof["reserve_ticks"] == 170 and proof["protected"] == proof["time_limits"] == 1
    assert proof["executed_ticks"] == 11520 and not proof["promote"]
    records[-1]["steps"] -= 1
    with pytest.raises(ValueError):
        _allocation(plan, records, files, {case["name"]:loss})


@pytest.mark.parametrize("field,index,value", [
    ("rows", (-2,13), 5.01), ("rows", (-3,13), 5.), ("rows", (-1,3), .1),
    ("rows", (20,4), 32.), ("robust_targets", (-1,26), .001), ("write", (-1,7), .001),
    ("robust_feedback", (-1,15), 5.01), ("robust_phase", -1, "settle"),
    ("source", (-1,0), 1), ("terminal_trace", (-1,0), 12.)])
def test_no_relabelled_missing_or_ambiguous_hold_loss(failed_hold, field, index, value):
    from workbench.research.analysis.go2_gen2_brake_credit import _unloaded

    _, case, z, ref = failed_hold
    z[field][index] = value
    with pytest.raises(ValueError):
        _unloaded(case, z, ref)
