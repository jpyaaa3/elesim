"""Matched v9/v15 summaries preserve the full denominator and role identity."""
from copy import deepcopy
from hashlib import sha256
import json

import pytest

from workbench.research.analysis.go2_gen2_surface_comparison import compare
from workbench.research.experiments.go2_gen2_surface_roles import KEYS, V9
from workbench.research.support.go2_gen2_surface_transport import LOADS, STRATUM


def pin(name):
    return sha256(name.encode()).hexdigest()


def row(name, role, mode, mass):
    active = role.startswith(("dr", "prev", "nom"))
    servo = dict(torque_ticks=360, position_ticks=280, support_ticks=11,
                 residual_torque_ticks=30 if active else 0, residual_position_ticks=0,
                 max_error_Nm=0.)
    ground = dict(reached=True, complete=True, ticks=640, fault="", surface={"normal": [0, 1]})
    record = dict(initial_hash=pin(name), command_hash=pin(name), environment_hash=pin(name),
                  criteria_version=2, profile="random", solver_free=True, independent=True,
                  reached=True, passed=True, fault="", status="PASS", ticks=640, release=340,
                  tracking_error=.1, stable_tick=100, unloaded_ms=10, brake_slip_mm=12.,
                  brake_peak_mm=200., brake_net_deg=1., sha256=pin(name+role),
                  transport=dict(mode=mode, load_kg=mass, held_bounded=True, bounded=True,
                                 servo=servo, ground=ground))
    if role.startswith("dr"):
        record["effect"] = dict(applied=True, next_tick=True, load_changed=True)
    if role.startswith("off"):
        record["authority"] = {"walk": {"active": 0}}
    return record


def panels(version):
    weights = V9.copy()
    if version == 15:
        weights = {k: pin(k) for k in V9}
        weights.update({"prev"+k[2:]: v for k, v in V9.items() if k.startswith("dr")})
    result = []
    for i, (mode, mass) in enumerate(LOADS):
        names = [f"surface3-carry-{i}-{key}" for key in KEYS]
        records = {role: {n: row(n, role, mode, mass) for n in names}
                   for role in ("base", *weights, "off226101", "off226102")}
        result.append(dict(panel=i, version=version, public_only=True, analysis_only=True,
                           training=False, promote=False, bundle=pin(str(version)),
                           weights=weights.copy(), records={STRATUM: records}))
    return result


@pytest.fixture
def previous():
    return panels(9)


@pytest.fixture
def current():
    return panels(15)


def test_contribution_and_drift(previous, current):
    name = "surface3-carry-0-WQ"
    old = previous[0]["records"][STRATUM]["dr226101"][name]
    old.update(status="FAIL", passed=False)
    new = current[0]["records"][STRATUM]["dr226101"][name]
    new["brake_peak_mm"] += 3.
    before = deepcopy((previous, current))
    out = compare(previous, current)
    assert json.loads(json.dumps(out, allow_nan=False)) == out
    assert (previous, current) == before
    assert out["analysis_only"] and out["public_only"] and not out["training"] and not out["promote"]
    assert len(out["previous"]["roles"]) == 7
    assert len(out["current"]["roles"]) == 9
    assert out["replay_vs_original"]["prev226101"]["recovered"] == [name]
    assert out["dr_vs_original"]["226101"]["common"] == 31
    dr = out["current"]["by_seed"]["226101"]
    assert dr["controls"]["prev226101"]["common"] == 32
    assert dr["controls"]["off226101"]["worst_delta"]["brake_peak_mm"] == 3.
    assert dr["effect"] == dict(applied=32, next_tick=32, load_changed=32)
    assert len(dr["passed_with_next_tick"]) == 32
    assert out["current"]["roles"]["dr226101"]["corrections"]["support_ticks"] == 32*11


def test_missed_exposure_and_abort_are_failures(previous, current):
    group = current[2]["records"][STRATUM]
    a, b, c = ("surface3-carry-2-"+key for key in KEYS[:3])
    miss = group["dr226102"][a]
    miss.update(reached=False, passed=False)
    miss["transport"]["bounded"] = miss["transport"]["ground"]["reached"] = False
    for role in ("dr226102", "prev226102"):
        abort = group[role][b]
        abort.update(fault="unloaded_stand", status="FAIL", reached=False, passed=False)
        abort["transport"]["bounded"] = False
        abort["transport"]["ground"].update(fault="unloaded_stand", complete=False)
    group["nom226102"][c].update(status="FAIL", passed=False)
    out = compare(previous, current)["current"]
    summary = out["roles"]["dr226102"]
    assert (summary["passed"], summary["exposed"], summary["executed"]) == (30, 30, 32)
    assert summary["unexposed"] == summary["failures"] == [a, b]
    assert summary["faults"] == {b: "unloaded_stand"}
    same = out["by_seed"]["226102"]["controls"]
    assert same["prev226102"]["both_failed"] == [b]
    assert same["prev226102"]["lost"] == same["prev226102"]["exposure_lost"] == [a]
    assert same["nom226102"]["recovered"] == [c]
    assert same["off226102"]["lost"] == [a, b]
    assert out["roles"]["dr226101"]["passed"] == 32


def test_no_observed_success(previous, current):
    for panel in current:
        for r in panel["records"][STRATUM]["dr226101"].values():
            r.update(reached=False, passed=False)
            r["transport"]["bounded"] = r["transport"]["held_bounded"] = False
    result = compare(previous, current)["current"]
    assert result["roles"]["dr226101"]["exposed"] == 0
    assert result["by_seed"]["226101"]["controls"]["prev226101"]["median_delta"] == {}


@pytest.mark.parametrize("field", ["initial_hash", "command_hash", "environment_hash", "release"])
@pytest.mark.parametrize("whole_panel", [True, False])
def test_mismatched_physical_case(previous, current, field, whole_panel):
    group = current[3]["records"][STRATUM]
    for role in group if whole_panel else ["prev226101"]:
        group[role]["surface3-carry-3-DE"][field] = 341 if field == "release" else pin("changed")
    with pytest.raises(ValueError):
        compare(previous, current)


@pytest.mark.parametrize("damage", [
    lambda p: p.pop(),
    lambda p: p.reverse(),
    lambda p: p[1].update(promote=True),
    lambda p: p[2].update(training=True),
    lambda p: p[2].update(bundle=pin("other")),
    lambda p: [x["weights"].update(prev226102=V9["dr226101"]) for x in p],
    lambda p: p[1]["weights"].update(dr226102=pin("other")),
    lambda p: p[0]["records"][STRATUM].pop("prev226101"),
    lambda p: p[1]["records"][STRATUM]["nom226101"].pop("surface3-carry-1-SE"),
    lambda p: p[1]["records"][STRATUM]["off226102"]["surface3-carry-1-SE"].update(stable_tick=25),
    lambda p: p[2]["records"][STRATUM]["off226102"]["surface3-carry-2-SE"]["authority"]["walk"].update(active=1),
    lambda p: p[1]["records"][STRATUM]["dr226102"]["surface3-carry-1-SE"].update(passed=False),
    lambda p: p[3]["records"][STRATUM]["dr226101"]["surface3-carry-3-SE"]["transport"].update(mode="G"),
    lambda p: p[2]["records"][STRATUM]["dr226101"]["surface3-carry-2-SE"]["transport"]["ground"].update(complete=False),
])
def test_invalid_comparison(previous, current, damage):
    damage(current)
    with pytest.raises(ValueError):
        compare(previous, current)


def test_wrong_original_weights(previous, current):
    for p in previous:
        p["weights"]["dr226102"] = V9["nom226102"]
    with pytest.raises(ValueError):
        compare(previous, current)
