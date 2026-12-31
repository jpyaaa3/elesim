"""Synthetic retention cases only. No stage-three development panels or jobs."""
from copy import deepcopy

import pytest

from workbench.research.analysis import go2_gen2_surface_keep_gate as gate
from workbench.research.analysis.go2_robust_acceptance_registry import digest


S1, S2 = map(str, gate.SEEDS)
DR = "dr"+S1


@pytest.fixture
def recipe():
    cases, info, panels = [], {}, {}

    def add(c, source, previous, reasons):
        cases.append(c)
        info[c["name"]] = dict(source=source, scene=gate.scene_id(c),
                               previous_success=previous, reasons=reasons)

    for i in range(gate.KEEP):
        c = dict(name=f"flat{i}", key=gate.COMMANDS[i % 8], n=350+i, tail=220)
        add(c, "legacy", [S1, S2], ["retained/2"])
    for split in "AB":
        panel = panels[split] = {s: {d: {} for d in gate.COMMANDS} for s in (S1, S2)}
        for key in gate.COMMANDS:
            for _ in range(2):
                name = "load"+str(len(cases))
                expected = dict(mode="G", payload=dict(mass_kg=.25), model_sha256=digest("G"))
                c = dict(name=name, key=key, n=410+len(cases), tail=300, split=split,
                         stratum="load", gen2_carry=dict(expected=expected))
                c["scene"] = gate.scene_id(c)
                add(c, "stage2/"+split, [S1, S2], [f"margin/2/{split}/{s}" for s in panel])
                for seed in panel:
                    panel[seed][key][name] = dict(minimum=.01)
    c = dict(name="restart", key="WQ", n=600, tail=300, split="A", stratum="arm_switch",
             path="D2", gen2_terminal="angular135", event_stop=True, dynamic=True,
             gen2_restart="stand", switch=[[180, [0, 0, 0]], [400, [.8, 0., 0.]]],
             gen2_probe=dict(q=[[0., 0., 0., 0.], [-.001, 0., 0., 0.]]))
    c["scene"] = gate.scene_id(c)
    add(c, "stage2/A", [S2], [f"recovered/2/base/{S2}"])
    return dict(stage=3, criteria_version=2, scope="prior_stage_retention", analysis_only=True,
                replay_required=True, promote=False, cases=cases, by_name=info, directional=panels)


def _stand(tail, hold):
    return dict(first_stand=1, final_hold=hold, stable_tick=tail-hold+1,
                confirmed_tick=tail-hold+5)


def _group(c):
    n, tail = c["n"], c["tail"]
    rule = gate.criteria(c)
    command, environment = gate.check_condition(c, c, tail=tail)
    evidence = dict(bounded=True, trim={}, damping={}, tracking=dict(ticks=n, maximum_error=0.))
    row = dict(criteria_version=2, profile=rule.name, passed=True, reached=True,
               command_hash=command, environment_hash=environment, initial_hash=digest(c["name"]),
               ticks=n+tail, release=n, independent=True, solver_free=True,
               fault="", execution="finished", status="PASS", reason="", first_violation=None,
               violations=[], roll=7., pitch=4., tracking_error=0., unloaded_ms=0,
               brake_slip_mm=1., brake_peak_mm=2., brake_net_deg=.01, transport=evidence,
               **_stand(tail, rule.hold))
    windows = [(150, 350)]
    if tail == 220:
        evidence["support"] = dict(readback_confirmed=True)
    elif "gen2_carry" in c:
        evidence.update(mode="G", load_kg=.25, plant_sha256=digest("G"),
                        geometry=dict(bounded=True), arm=dict(readback_confirmed=True))
    else:
        row["intermediate_stops"] = [dict(release=180, restart=400, **_stand(220, 100))]
        evidence.update(delivery=dict(reached=True), torque=dict(readback=True),
                        rates=dict(complete=True), restart=dict(restarted_on_time=True))
        evidence["tracking"]["ticks"] -= 220
        windows = [(130, 180), (350, 400), (550, 600)]
    commands = gate.commanded(c, n)
    row["windows"] = [dict(start=a, end=b, command=commands[a].tolist(), mean_abs_yaw=0.,
                           ratios=[100. for v in commands[a] if v]) for a, b in windows]
    return {r: dict(deepcopy(row), sha256=digest([c["name"], r])) for r in gate.LABELS}


def _fail(x, reason="tracking", tick=350):
    x.update(status="FAIL", reason=reason, first_violation=tick,
             violations=[[tick, reason]], passed=False)
    if reason == "tracking":
        x["windows"][0]["ratios"][0] = 80.
        x["tracking_error"] = 20.


def test_all_rechecked_and_not_promoted(recipe):
    scores = {c["name"]: _group(c) for c in reversed(recipe["cases"])}
    result = gate.summarize(recipe, scores)
    assert result["retained"] and not result["stop"] and result["missing"] == 0
    assert result["physical_runs"] == 9*result["total"] == 9*111
    assert not result["promote"] and not result["final_accepted"]
    assert result["seeds"][S1]["previous_required"] == 110
    assert result["seeds"][S2]["previous_required"] == 111
    assert result["seeds"][S1]["comparisons"]["prev"+S1]["common"] == 111


def test_partial_is_not_complete_and_original_success_survives_brake_regression(recipe):
    empty = gate.summarize(recipe, {})
    assert empty["missing"] == empty["total"] and not empty["retained"] and not empty["stop"]
    group = _group(recipe["cases"][2])
    scores = {"flat2": group}
    partial = gate.summarize(recipe, scores)
    assert partial["executed"] == 1 and not partial["retained"] and not partial["stop"]
    for tag in (DR, "prev"+S1, "off"+S1, "off"+S2, "base"):
        _fail(group[tag])
    result = gate.summarize(recipe, scores)
    seed = result["seeds"][S1]
    assert result["stop"] and not result["retained"] and not result["seeds"][S2]["reject"]
    assert seed["historical_lost"] == ["flat2"] and "flat2" in seed["lost"]
    assert not seed["unsafe"] and not seed["comparisons"]["prev"+S1]["lost"]


@pytest.mark.parametrize("passes", [(), ("prev"+S1,), ("base", "off"+S1, "off"+S2)])
def test_new_control_success_and_seed_specific_obligations(recipe, passes):
    group = _group(recipe["cases"][-1])
    for tag in (DR, "prev"+S1, "off"+S1, "off"+S2, "base"):
        if tag not in passes:
            _fail(group[tag], tick=180)
    result = gate.summarize(recipe, {"restart": group})
    seed = result["seeds"][S1]
    assert result["stop"] == bool(passes) == bool(seed["lost"])
    assert not seed["unsafe"] and not seed["historical_lost"]
    assert seed["comparisons"]["nom"+S1]["lost"] == ["restart"]
    assert not result["seeds"][S2]["reject"]


def test_stand_revoked_is_unsafe_even_without_an_obligation(recipe):
    group = _group(recipe["cases"][-1])
    for tag in ("prev"+S1, "off"+S1, "off"+S2, "base"):
        _fail(group[tag], tick=180)
    group[DR]["confirmed_tick"] = 5
    _fail(group[DR], "stand_revoked", 606)
    result = gate.summarize(recipe, {"restart": group})
    assert result["stop"] and result["seeds"][S1]["unsafe"] == ["restart"]
    assert result["seeds"][S1]["stand_failed"] == ["restart"]
    assert not result["seeds"][S1]["lost"]


def test_aborted_role_counts_as_physical_failure_not_missing(recipe):
    c = recipe["cases"][gate.KEEP]
    group = _group(c)
    x = group[DR]
    _fail(x, "early_termination", 140)
    x.update(fault="unloaded_stand", ticks=140, execution="aborted", windows=[], tracking_error=None,
             reached=False, transport=dict(bounded=False, trim={}, tracking=dict(ticks=140, maximum_error=0.)))
    x["violations"].append([140, x["fault"]])
    for k in ("stable_tick", "confirmed_tick", "first_stand", "final_hold"):
        del x[k]
    result = gate.summarize(recipe, {c["name"]: group})
    assert result["executed"] == 1 and result["physical_runs"] == 9 and result["stop"]
    assert result["seeds"][S1]["unsafe"] == [c["name"]]
    assert result["seeds"][S1]["lost"][c["name"]]["tick"] == 140


def test_loaded_h_rail_must_be_delivered_and_motion_only_pass_is_not_retention(recipe):
    c = recipe["cases"][gate.KEEP]
    c.update(stratum="load_arm", dynamic=True, gen2_probe=dict(q=[[0., 0., 0., 0.]]))
    c["gen2_carry"]["expected"].update(mode="H", model_sha256=digest("H"))
    c["gen2_carry"]["certificate"] = dict(rail=dict(span_mm=30.))
    recipe["by_name"][c["name"]]["scene"] = c["scene"] = gate.scene_id(c)
    group = _group(c)
    for row in group.values():
        row["transport"].update(mode="H", plant_sha256=digest("H"), rail_error_mm=.5,
                                rates=dict(complete=True), span_mm=30.)
    scores = {c["name"]: group}
    assert not gate.summarize(recipe, scores)["stop"]
    group[DR]["transport"]["span_mm"] = 25.
    with pytest.raises(ValueError, match="rail travel"):
        gate.summarize(recipe, scores)
    group[DR]["transport"]["bounded"] = group[DR]["reached"] = group[DR]["passed"] = False
    result = gate.summarize(recipe, scores)
    assert result["stop"] and not result["seeds"][S1]["stand_failed"]
    assert result["seeds"][S1]["lost"][c["name"]]["reason"] == "missing exposure"


@pytest.mark.parametrize("bad", [
    lambda g: g.pop("nom"+S2),
    lambda g: g[DR].update(sha256=g["base"]["sha256"]),
    lambda g: g[DR].update(command_hash=digest("unpaired")),
    lambda g: g[DR].update(ticks=820),
    lambda g: g[DR].update(final_hold=99, stable_tick=202, confirmed_tick=206),
    lambda g: g[DR]["intermediate_stops"].clear(),
    lambda g: g[DR]["windows"].pop(),
    lambda g: g[DR]["windows"][1].update(mean_abs_yaw=.081),
    lambda g: g[DR]["transport"]["tracking"].update(ticks=379),
    lambda g: g[DR]["transport"]["restart"].update(restarted_on_time=False),
    lambda g: g[DR].update(brake_slip_mm=float("nan")),
    lambda g: g[DR].update(solver_free=False),
    lambda g: g[DR].update(roll=15.01),
])
def test_incomplete_or_contradictory_role_is_invalid_evidence(recipe, bad):
    group = _group(recipe["cases"][-1])
    bad(group)
    with pytest.raises(ValueError):
        gate.summarize(recipe, {"restart": group})


@pytest.mark.parametrize("bad", [
    lambda r: r["by_name"]["flat0"].update(previous_success=[S1]),
    lambda r: r["by_name"]["restart"].update(previous_success=[S1]),
    lambda r: r["directional"]["A"][S2].pop(gate.COMMANDS[0]),
    lambda r: r["cases"].pop(0),
    lambda r: r.update(replay_required=False),
])
def test_missing_frozen_obligation_is_rejected_before_scoring(recipe, bad):
    bad(recipe)
    with pytest.raises(ValueError):
        gate.summarize(recipe, {})
