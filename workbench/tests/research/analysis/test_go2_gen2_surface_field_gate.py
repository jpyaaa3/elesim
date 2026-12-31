"""Synthetic timelines only. Never construct or open field registrations."""
from copy import deepcopy

import pytest

from workbench.research.analysis import go2_gen2_surface_field_gate as gate
from workbench.research.analysis.go2_gen2_panels import paired_motion

BUNDLE = gate.digest("synthetic physical bundle")
DR = "dr226101"


def _sample(i, split):
    kind, index, key = gate.STRATA[3][i//32], i//8 % 4, gate.COMMANDS[i % 8]
    n = 400+i+(split == "B")*100
    ticks = n+300
    surface = dict(normal=[1., 0.], offset_m=.3, before=.68, after=.92)
    label = "carry" if kind == gate.STRATUM else kind
    name = f"surface3-{split}-{label}-{index}-{key}"
    case = dict(n=n, key=key, name=name, split=split, seed=123, stratum=kind,
                gen2_stage_three=True, gen2_surface_field=True, gen2_surface=surface,
                tail=300, path="D2", promote=False, analysis_only=True)
    ground = dict(ticks=ticks, fault="", complete=True, surface=surface, reached=True,
                  feet={key: dict(active_loaded_ticks=250) for key in gate.FEET},
                  boundary=True, transitioned_feet=["RL"])
    servo = dict(torque_ticks=n, position_ticks=300, residual_torque_ticks=0,
                 residual_position_ticks=0, max_error_Nm=1.e-7)
    transport = dict(ground=ground, bounded=True, servo=servo)
    if kind == gate.STRATUM:
        mode, kg = gate.LOADS[index]
        model = gate.digest([mode, kg])
        target = dict(mode=mode, model_sha256=model, payload=dict(mass_kg=kg))
        case.update(dynamic=True, gen2_probe=dict(q=[[.02, .01, .2, .4], [.1, .01, .2, .4]]),
                    gen2_carry=dict(expected=target, certificate=dict(rail=dict(span_mm=80.))))
        transport.update(held_bounded=True, mode=mode, plant_sha256=model, load_kg=kg,
                         arm=dict(readback_confirmed=True), rates=dict(complete=True),
                         geometry=dict(bounded=True), span_mm=80., rail_error_mm=.3)
        if mode == "G":
            case["gen2_grip_sweep"] = True
            transport.update(contacts=0, axes={k: dict(reached=True) for k in "0123"})
    else:
        transport.update(support=dict(readback_confirmed=True), reverse=None)
        if kind == "friction_reverse":
            case.update(switch=[[100, [.8, 0., -.8]]])
            transport["reverse"] = dict(switch_tick=100, command_observed=True)
    case["scene"] = gate.scene_id(case)
    rows, masks = {}, {}
    for role in gate.LABELS:
        x = rows[role] = dict(sha256=gate.digest([role, name]), criteria_version=2, profile="random",
                              passed=True, execution="finished", status="PASS", fault="", reached=True,
                              release=n, ticks=ticks, final_hold=100, stable_tick=201, independent=True,
                              solver_free=True, violations=[], first_violation=None, reason="",
                              initial_hash=gate.digest("init"), environment_hash=gate.digest(surface),
                              command_hash=gate.digest([key, n]), transport=deepcopy(transport),
                              tracking_error=3., unloaded_ms=0, brake_slip_mm=12., brake_net_deg=.3,
                              brake_peak_mm=21., roll=15., pitch=8.)
        masks[role] = (False,)*200 + (True,)*100
        if role != "base":
            active = int(not role.startswith("off"))
            x.update(authority=dict(walk=dict(ticks=n, active=active), decel=dict(ticks=0, active=0),
                                    landing=dict(ticks=300, active=0)))
            x["transport"]["servo"]["residual_torque_ticks"] = active
        if role.startswith("dr"):
            x.update(tracking_error=2., effect=dict(applied=True, next_tick=True, first_request=1,
                                                    first_write=2, first_response=3, max_write_delta=.1))
    return gate.Observation(case, rows, masks)


def _prefix(n=8, split="A"):
    return [_sample(i, split) for i in range(n)]


def _fail(o, *, reason="tracking", prior=False):
    roles = (DR,) if prior else (DR, "base", "prev226101", "off226101", "off226102")
    for role in roles:
        o.scores[role].update(passed=False, status="FAIL", violations=[[350, reason]],
                              first_violation=350, reason=reason)


def test_eligible_pair_at_thresholds_and_nominal_only_losses():
    panels = []
    for split in "AB":
        rows = _prefix(96, split)
        for i in (0, 33, 66):
            _fail(rows[i])
        result, current = gate.summarize(split, rows, BUNDLE)
        assert not result["stop"] and not result["missing"] and not result["promote"]
        one, two = result["seeds"].values()
        assert one["action"] == "motion_pass" and one["passed"] == one["responded"] == 93
        assert one["lost"] == [] and len(one["comparisons"]["nom226101"]["lost"]) == 3
        assert one["comparisons"]["off226101"]["median_delta"]["tracking_error"] == -1.
        assert one["direction"]["WQ"] == dict(passed=11, executed=12)
        assert all(group["passed"] == 31 for group in one["stratum"].values())
        assert two["passed"] == len(two["physical_response"]) == 96
        panels.extend(current)
    assert sorted(paired_motion(3, panels, gate.SEEDS).values()) == [93, 93, 96, 96]


def test_early_stop_or_continue_without_a_witness():
    for n in (0, 8, 88, 96):
        rows = _prefix(n)
        for o in rows:
            o.scores[DR]["effect"].update(applied=False, next_tick=False)
        report, _ = gate.summarize("A", rows, BUNDLE if n else None)
        assert report["missing"] == 96-n and not report["promote"]
        assert report["seeds"]["226101"]["action"] == ("hold" if n == 96 else "continue")
        assert report["stop"] == (n == 96)


@pytest.mark.parametrize("fault,action", [
    ("direction", "half_step"), ("stratum", "hold"), ("unsafe", "rollback"),
    ("exposure", "rollback"), ("aborted", "rollback"), ("revoked", "rollback"),
    ("lost", "rollback"), ("parent", "rollback"),
])
def test_first_decisive_failure(fault, action):
    rows = _prefix(40 if fault in ("direction", "aborted") else 8)
    o = rows[-1]
    x = o.scores[DR]
    if fault in ("direction", "stratum"):
        _fail(rows[7 if fault == "direction" else 0])
        _fail(o)
    elif fault == "unsafe":
        _fail(o, reason="recovery")
    elif fault == "exposure":
        x.update(passed=False, reached=False)
        x["transport"]["bounded"] = False
        x["transport"]["ground"].update(reached=False, transitioned_feet=[])
    elif fault == "aborted":
        _fail(o, reason="guard")
        x.update(execution="aborted", ticks=350, fault="guard", reached=False)
        x["transport"].update(bounded=False, held_bounded=False)
        x["transport"]["ground"].update(ticks=350, complete=False, fault="guard")
        x["transport"]["servo"].update(torque_ticks=350, position_ticks=0)
        o.stand[DR] = ()
        del x["authority"], x["stable_tick"], x["final_hold"]
    elif fault == "revoked":
        _fail(o, reason="stand_revoked")
        o.stand[DR] = (True,)*5 + (False,)*195 + (True,)*100
    elif fault == "parent":
        parent = o.scores["prev226101"].copy()
        _fail(o)
        o.scores["prev226101"] = parent
    else:
        _fail(o, prior=True)
    report, _ = gate.summarize("A", rows, BUNDLE)
    seed = report["seeds"]["226101"]
    assert report["stop"] and report["missing"] == 96-len(rows) and seed["action"] == action
    assert not report["seeds"]["226102"]["reject"]
    if fault in ("lost", "parent"):
        assert seed["lost"] == [o.case["name"]]


@pytest.mark.parametrize("bad", [
    "split", "order", "short", "copy", "raw", "off", "hash", "clock", "mask", "profile",
    "arm", "rail", "reverse", "feet", "off_motion", "seed", "public",
])
def test_invalid_evidence_stops_review(bad):
    rows = _prefix({"arm":40, "rail":48, "reverse":72}.get(bad, 8))
    o = rows[-1]
    x = o.scores[DR]
    if bad == "split":
        o.case["split"] = "B"
    elif bad == "order":
        rows[-1], rows[-2] = rows[-2], rows[-1]
    elif bad == "short":
        rows.pop()
    elif bad == "copy":
        # Hash a reflected WQ command again with the new label.
        rows[1].case["n"] = rows[0].case["n"]
        rows[1].case["scene"] = gate.scene_id(rows[1].case)
        assert rows[1].case["scene"] == rows[0].case["scene"]
    elif bad == "raw":
        x["sha256"] = rows[0].scores["nom226101"]["sha256"]
    elif bad == "off":
        del o.scores["off226102"]
    elif bad == "hash":
        x["initial_hash"] = gate.digest("different")
    elif bad == "clock":
        x["effect"]["first_response"] += 1
    elif bad == "mask":
        o.stand[DR] = o.stand[DR][1:]
    elif bad == "profile":
        x["profile"] = "flat"
    elif bad == "arm":
        x["transport"]["axes"]["2"]["reached"] = False
    elif bad == "rail":
        x["transport"]["span_mm"] -= 2.1
    elif bad == "reverse":
        x["transport"]["reverse"]["switch_tick"] += 1
    elif bad == "feet":
        x["transport"]["ground"]["feet"]["RL"]["active_loaded_ticks"] = 0
    elif bad == "off_motion":
        o.scores["off226101"]["tracking_error"] += .1
    elif bad == "seed":
        o.case["seed"] += 1
    else:
        o.case["gen2_surface_field"] = False
    with pytest.raises(ValueError):
        gate.summarize("A", rows, BUNDLE)
