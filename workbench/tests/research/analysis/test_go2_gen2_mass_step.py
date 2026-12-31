import pytest
from workbench.research.analysis.go2_gen2_mass_step import assess, ROLES, COMMANDS
from workbench.research.support.go2_gen2_carry_plan import panels


def evidence(mass=.25,prefix="credit42"):
    def row(mode):
        return dict(criteria_version=2, profile="random", release=385, solver_free=True,
                    independent=True, ticks=685, final_hold=105, violations=[], passed=True,
                    reached=True, fault="", execution="finished", initial_hash="i",
                    command_hash="c", environment_hash="e",
                    transport=dict(mode=mode,load_kg=mass,bounded=True,trim={}))
    return {k:dict(trial=prefix+k, promote=False, public_only=True, weights={"dr":"v3"},
                   records={k:{r:{k+"-d2-"+d+"-385":row(mode) for d in COMMANDS} for r in ROLES}})
            for k,mode in (("tip","G"),("matched","H"))}


def test_only_a_shared_failure_triggers_halving():
    data=evidence()
    group=data["tip"]["records"]["tip"]
    key="tip-d2-WE-385"
    for role in ("dr226101","off226101","base"):
        group[role][key].update(violations=[[512,"body_envelope"]], passed=False, fault="body_envelope",
                                execution="aborted",ticks=512,final_hold=None,reached=False)
        report=assess(data,"credit42",.25)
        assert report["subdivide"] == (role=="base")
        assert not report["promote"]
    assert report["seeds"]["226101"]["unsafe"]==[key]
    assert report["seeds"]["226102"]["passed"]==16


@pytest.mark.parametrize("change", [dict(reached=False),dict(violations=[[0,"preparation"]],passed=False),
                                   dict(command_hash="other"),dict(ticks=684),dict(profile="flat")])
def test_missing_or_different_measurement_does_not_open_half_step(change):
    data=evidence()
    data["tip"]["records"]["tip"]["base"]["tip-d2-WQ-385"].update(change)
    with pytest.raises(ValueError):
        assess(data,"credit42",.25)


def test_two_steps_only_and_no_promotion():
    data=evidence(.0625,"half49")
    assert assess(data,"half49",.0625)["revisit_original"]
    for rows in data["matched"]["records"]["matched"].values():
        rows["matched-d2-AE-385"].update(final_hold=99,passed=False,violations=[[586,"home100"]])
    verdict=assess(data,"half49",.0625)
    assert not any(verdict[k] for k in ("subdivide","promote","revisit_original"))
    with pytest.raises(ValueError):
        next(panels(sphere_kg=.03125))


def chain(depth):
    history = [evidence(), evidence(.125, "half48"), evidence(.0625, "half49")][:depth+1]
    weights = {r: r+"-v3" for r in ROLES if r.startswith(("nom", "dr"))}
    for pair in history:
        for panel in pair.values():
            panel["weights"] = weights.copy()
    for pair in history[:-1]:
        for rows in pair["tip"]["records"]["tip"].values():
            rows["tip-d2-WE-385"].update(violations=[[600,"home100"]],passed=False,final_hold=65)
    rail = evidence()["matched"]
    rail.update(trial="rail57d"+str(depth), weights=weights)
    group = rail["records"].pop("matched")
    rail["records"]["rail65"] = group
    for rows in group.values():
        for d in COMMANDS:
            x = rows["rail65-cylinder-"+d] = rows.pop("matched-d2-"+d+"-385")
            x["transport"].update(load_kg=.5/2**depth,span_mm=65,rail_error_mm=.5,
                                  arm=dict(readback_confirmed=True),rates=dict(complete=True))
    return history, rail


@pytest.mark.parametrize("depth", [1,2])
def test_training_replays_parent_failures_and_checks_measured_rail(depth):
    from workbench.research.analysis.go2_gen2_mass_step import training_step
    history, rail = chain(depth)
    result = training_step(history,rail)
    assert result["repeat_original"] and not result["promote"] and result["depth"]==depth
    group = rail["records"]["rail65"]
    x = group["off226102"]["rail65-cylinder-WE"]
    for field, bad in (("span_mm",18), ("load_kg",0), ("rail_error_mm",1.01)):
        old=x["transport"][field]
        x["transport"][field]=bad
        with pytest.raises(ValueError):
            training_step(history,rail)
        x["transport"][field]=old
    history[0]["tip"]["weights"]["dr226101"]="unregistered"
    with pytest.raises(ValueError):
        training_step(history,rail)


def test_static_repair_never_replaces_an_eligible_block():
    from workbench.research.support.go2_gen2_recovery_gate import static_recovery
    history, rail = chain(2)
    weights = rail["weights"]
    with pytest.raises(ValueError):
        static_recovery(history, weights)
    rows = history[-1]["matched"]["records"]["matched"]
    key = "matched-d2-WQ-385"
    for role in ("dr226101", "dr226102", "base", "off226101", "off226102"):
        rows[role][key].update(passed=False, violations=[[620, "home100"]], final_hold=65)
        if role != "off226102":
            with pytest.raises(ValueError):
                static_recovery(history, weights)
    report = static_recovery(history, weights)
    assert report["shared"] == [key] and report["training_only"] and not report["promote"]
    for bad in (history[:-1], history + history[-1:]):
        with pytest.raises(ValueError):
            static_recovery(bad, weights)
    with pytest.raises(ValueError):
        static_recovery(history, dict(weights, dr226101="changed"))
    rows["base"][key]["initial_hash"] = "different"
    with pytest.raises(ValueError):
        static_recovery(history, weights)


def test_repair_keeps_successful_seed_when_only_one_shares_baseline_failure():
    from workbench.research.support.go2_gen2_recovery_gate import static_recovery
    history, rail = chain(2)
    rows = history[-1]["tip"]["records"]["tip"]
    key = "tip-d2-WQ-385"
    for role in ("dr226101", "base", "off226101", "off226102"):
        rows[role][key].update(passed=False, violations=[[516, "body_envelope"]],
                               fault="body_envelope", execution="aborted", ticks=516,
                               final_hold=None, reached=False)
    report = static_recovery(history, rail["weights"])
    assert report["shared"] == [key] and not report["promote"]
    assert report["reports"][-1]["seeds"]["226102"]["passed"] == 16
