"""Synthetic public partitions. No development inputs are generated."""
from copy import deepcopy
from hashlib import sha256
import json

import pytest

from workbench.research.analysis.go2_gen2_surface_screen import (
    KEYS, PARENTS, SEEDS, STRATA, STRATUM, V9, _timing, certified_weights, review, scene_id)
from workbench.research.experiments.go2_compound_matrix import velocity
from workbench.research.support.go2_gen2_surface_transport import LOADS


def pin(value):
    return sha256(str(value).encode()).hexdigest()


def _panel(kind, index, weights, version):
    loaded = kind == STRATUM
    reverse = kind == "friction_reverse"
    roles = {"base": {}, **{r: {} for r in weights}, **{"off"+s: {} for s in SEEDS}}
    trial = f"{kind}-{index}"
    rows = []
    for j, key in enumerate(KEYS):
        name = f"surface3-carry-{index}-{key}" if loaded else trial+"-"+key
        code = index*8+j+32*(2 if loaded else int(reverse))
        surface = dict(normal=[1., 0.], offset_m=0., before=.65+code/400., after=.65+code/400.)
        case = dict(name=name, key=key, n=481, tail=300, gen2_surface=surface, stratum=kind)
        if reverse:
            case["switch"] = [[190, velocity(key[0]+("E" if key[1] == "Q" else "Q")).tolist()]]
        case["scene"] = scene_id(case)
        rows.append(case)
        for role in roles:
            active = role.startswith(("prev", "dr", "nom"))
            ground = dict(boundary=False, surface=surface, fault="", ticks=781, reached=True, complete=True)
            servo = dict(torque_ticks=501, position_ticks=280, support_ticks=13, max_error_Nm=0.,
                         residual_position_ticks=0, residual_torque_ticks=10 if active else 0)
            t = dict(ground=ground, servo=servo, bounded=True)
            if loaded:
                mode, mass = LOADS[index]
                t.update(mode=mode, load_kg=mass, held_bounded=True)
            else:
                t.update(transitions=[], reverse=dict(
                    switch_tick=190, command_observed=True, dispatch_tick=190, response_tick=196,
                    latency_ms=60) if reverse else None)
            row = dict(sha256=pin((name, role)), release=481, ticks=781, final_hold=144,
                       profile="random", criteria_version=2, independent=True, solver_free=True,
                       reached=True, status="PASS", passed=True, fault="", execution="finished",
                       violations=[], reason="", first_violation=None, roll=4., pitch=8.,
                       initial_hash=pin(name), command_hash=pin(name), environment_hash=pin(name),
                       transport=t, tracking_error=3., brake_slip_mm=5., brake_peak_mm=155.,
                       brake_net_deg=.1, stable_tick=157, unloaded_ms=0)
            if role != "base":
                row["authority"] = {"walk": {"active": int(active)}}
            if role.startswith("dr"):
                row["effect"] = dict(applied=True, next_tick=True, load_changed=True,
                                     first_write=1, first_response=2)
            roles[role][name] = row
    out = dict(trial=trial, weights=dict(weights), bundle=pin((loaded, version)), records={kind: roles},
               training=False, promote=False, analysis_only=True, public_only=True, version=version, panel=index)
    if not loaded:
        out.update(stratum=kind, timing={role: _timing(d) for role, d in roles.items()})
    return out, rows


@pytest.fixture
def records():
    old = [_panel(STRATUM, i, V9, 9)[0] for i in range(4)]
    weights = {**{r: pin(r) for r in V9}, **PARENTS}
    loaded, free, plans = [], [], {}
    for i in range(4):
        for kind in (STRATUM, *STRATA):
            panel, rows = _panel(kind, i, weights, 15)
            (loaded if kind == STRATUM else free).append(panel)
            plans[panel["trial"]] = rows
    return old, loaded, free, plans, weights


def test_proof_is_screening_only(records):
    out = review(*records)
    assert out == json.loads(json.dumps(out, allow_nan=False))
    assert out["screen_passed"] and out["observed_both_seeds"]
    assert out["executed"] == 96 and out["physical_runs"] == 864 and len(out["groups"]) == 6
    assert not out["promote"] and not out["training"] and not out["final_accepted"]
    for seed, record in out["seeds"].items():
        assert len(record["physical_response"]) == 96 and record["reversals"] == 32
        assert record["paired"]["off"+seed]["common"] == 96


def _fail(panel):
    roster = next(iter(panel["records"].values()))
    row = next(iter(roster["dr226101"].values()))
    row.update(passed=False, status="FAIL", violations=[[310, "tracking"]],
               first_violation=310, reason="tracking")
    if "timing" in panel:
        panel["timing"]["dr226101"] = _timing(roster["dr226101"])


def test_stopped_public_run_does_not_fill_missing_rows(records):
    old, loaded, free, plans, weights = records
    _fail(free[0])
    first = free[:2]
    plans = {p["trial"]: plans[p["trial"]] for p in loaded+first}
    out = review(old, loaded, first, plans, weights)
    assert out["missing"] == 48 and not out["screen_passed"]
    assert len(out["groups"]["free0"]["seeds"]["226101"]["lost"]) == 1
    with pytest.raises(ValueError):
        review(*records)


def test_loaded_loss_and_no_witness_are_distinct(records):
    _fail(records[1][3])
    out = review(*records)
    assert not out["screen_passed"] and out["observed_both_seeds"]
    assert out["seeds"]["226101"]["lost_original"] == ["surface3-carry-3-WQ"]
    for panel in records[1]+records[2]:
        for row in next(iter(panel["records"].values()))["dr226102"].values():
            row["effect"].update(next_tick=False, first_response=None)
    assert not review(*records)["observed_both_seeds"]


@pytest.mark.parametrize("damage", ["wrong_actor", "wrong_material", "duplicate", "missing",
                                    "clock", "hold", "off", "subset", "no_crossing", "dispatch"])
def test_malformed_public_evidence(records, damage):
    old, loaded, free, plans, weights = records
    entry = free[1]
    base = entry["records"]["friction_reverse"]
    rows = plans[entry["trial"]]
    name = rows[0]["name"]
    row = base["dr226102"][name]
    if damage == "wrong_actor":
        entry["weights"]["dr226102"] = pin("other")
    elif damage == "wrong_material":
        rows[0]["gen2_surface"] = deepcopy(rows[0]["gen2_surface"])
        rows[0]["gen2_surface"]["after"] = .94
        rows[0]["scene"] = scene_id(rows[0])
    elif damage == "duplicate":
        rows[1]["scene"] = rows[0]["scene"]
    elif damage == "missing":
        del base["nom226102"][name]
    elif damage == "clock":
        row["effect"]["first_response"] = 3
    elif damage == "hold":
        row["final_hold"] = 99
    elif damage == "off":
        base["off226101"][name]["authority"]["walk"]["active"] = 1
    elif damage == "subset":
        del free[2:]
        plans = {p["trial"]: plans[p["trial"]] for p in loaded+free}
    elif damage == "no_crossing":
        row["transport"]["ground"].update(boundary=True, transitioned_feet=[])
    elif damage == "dispatch":
        row["transport"]["reverse"]["switch_tick"] += 1
    with pytest.raises(ValueError):
        review(old, loaded, free, plans, weights)

def test_sorted_disk_keys_preserve_original_failure_order(records):
    old, loaded, free, plans, weights = records
    panel = free[1]
    motion = panel["records"]["friction_reverse"]["nom226102"]
    for key in list(motion)[:3]:
        motion[key].update(status="FAIL", passed=False, violations=[[190, "tracking"]])
    panel["timing"]["nom226102"] = _timing(motion)
    restored = json.loads(json.dumps(records, sort_keys=True, allow_nan=False))
    assert review(*restored)["screen_passed"]


def test_training_parents_cannot_overwrite_current_dr_weights():
    current = {k: pin("new-"+k) for k in V9}
    receipt = dict(version=15, weights=current, parents={"dr"+s: V9["dr"+s] for s in SEEDS})
    result = certified_weights(receipt)
    assert len(result) == 6 and set(result) == set(V9) | set(PARENTS)
    assert result != {**current, **receipt["parents"]}
    for seed in SEEDS:
        assert result["prev"+seed] == V9["dr"+seed]
        assert result["dr"+seed] == current["dr"+seed]
    for invalid in (dict(version=9), dict(parents=PARENTS), dict(parents={"dr"+s: pin(s) for s in SEEDS}),
                    dict(weights={**current, **PARENTS}), dict(weights=receipt["parents"])):
        with pytest.raises(ValueError):
            certified_weights({**receipt, **invalid})
