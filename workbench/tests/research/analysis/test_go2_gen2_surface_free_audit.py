"""Unloaded public comparisons retain actual loads and command response clocks."""
import json

import numpy as np
import pytest

from workbench.research.analysis import go2_gen2_surface_free_audit as panel
from workbench.research.analysis.go2_compound_score import commanded
from workbench.research.experiments import go2_gen2_surface_free_roles as roles


def trace(*, crossed=True, response=True, abort=False):
    case = dict(name="surface3-friction_reverse-0-WQ", key="WQ", n=140, tail=300, path="D2",
                gen2_surface=dict(before=.7, after=.9, offset_m=.2, normal=[1., 0.]),
                switch=[[81, [-.8, 0., .8]]])
    expanded = dict(case, name="dr226101-"+case["name"], gen2_screen="dr226101",
                    gen2_free_roles=dict(version=15))
    n = 75 if abort else 440
    rows = np.zeros((n+1, 59))
    rows[:, 0] = np.arange(n+1)
    rows[:, 56:] = commanded(case, n)
    rows[:, 10:14] = [21., 32., 23., 27.]
    rows[:, 1] = .007*np.arange(n+1)
    if response:
        rows[86:, 1] -= .014*np.arange(1, max(n-84, 1))
    rows[80:, 44] = .3 if crossed else 0.
    reactions = np.zeros((n, 4, 3))
    reactions[:, :, 2] = rows[1:, 10:14]
    costs, writes = np.zeros((n, 4)), np.zeros((n, 19))
    costs[:140:2, 0] = .0001
    writes[:, 0] = 1.
    writes[140:, 1] = 1.
    terminal = np.zeros((max(n-140, 0), 39))
    terminal[:, 0] = np.arange(140, n)
    actor = np.zeros((n, 50))
    actor[:, 0] = np.arange(n)
    actor[140:, 1] = 1.
    requests = np.zeros((n, 39))
    requests[:, :3] = rows[:-1, 56:]
    z = dict(case=json.dumps(dict(expanded, boot=True)), rows=rows, write=writes,
             fault="body_envelope" if abort else "", mu=np.full(4, .8), solver_meta="{}",
             gen2_material=np.where(rows[:-1, 44:56:3] >= .2, .9, .7), gen2_reaction=reactions,
             timing=costs, pressure_pair=np.zeros((n, 24)), terminal_trace=terminal,
             robust_targets=actor, trace=requests)
    return z, expanded, case


@pytest.fixture
def observe(monkeypatch):
    def static(z, case, role, stand, parents, empty):
        assert "gen2_free_roles" not in case and empty == "calibration"
        return dict(bounded=True, support=dict(readback_confirmed=True))

    monkeypatch.setattr(panel, "_measure", static)

    def call(z, expanded, case):
        return panel._observation(z, expanded, case, "dr226101", {}, {}, "calibration", False)
    return call


def test_load_and_reversal_are_distinct_observations(observe):
    data = observe(*trace())
    json.dumps(data, allow_nan=False)
    assert data["bounded"] and data["ground"]["transitioned_feet"] == ["FL"]
    assert data["transitions"][0]["after"]["tick"] == 81
    assert data["servo"]["torque_ticks"] == 140
    reverse = data["reverse"]
    assert (reverse["dispatch_tick"], reverse["response_tick"], reverse["latency_ms"]) == (82, 86, 50)
    assert reverse["feet"]["FR"]["after"]["normal_n"] == 32.
    assert data["analysis_only"] and not data["promote"]


def test_no_new_motion_gate_and_no_survivor_filter(observe):
    rows = {}
    for name, options in (("delayed", dict(response=False)), ("miss", dict(crossed=False)),
                          ("aborted", dict(abort=True))):
        data = observe(*trace(**options))
        ground = data["ground"]
        rows[name] = dict(transport=data, fault=ground["fault"], reached=data["bounded"],
                          ticks=ground["ticks"], independent=True, solver_free=True,
                          criteria_version=2, profile="random", passed=data["bounded"],
                          status="FAIL" if ground["fault"] else "PASS")
    summary = panel._timing(rows)
    assert summary["executed"] == summary["reversals"] == 3
    assert summary["dispatched"] == summary["observed"] == 2
    assert summary["sign_changed"] == summary["passed"] == 1
    assert summary["unexposed"] == summary["failures"] == ["miss", "aborted"]
    assert summary["faults"] == {"aborted": "body_envelope"}
    assert summary["latency_ms"] == {"delayed": None, "miss": 50, "aborted": None}
    rows["miss"]["passed"] = True
    with pytest.raises(ValueError):
        panel._timing(rows)


@pytest.mark.parametrize("damage", ["solver", "metadata", "actor", "force", "material", "proof", "write"])
def test_invalid_controller_or_motor_trace_rejected(observe, damage):
    z, expected, case = trace()
    if damage == "solver":
        z["timing"][0, 1] = .001
    if damage == "metadata":
        z["solver_meta"] = '{"other": 3}'
    if damage == "actor":
        del z["robust_targets"]
    if damage == "force":
        z["gen2_reaction"][81, 0, 2] += 2.
    if damage == "material":
        z["gen2_material"][80, 0] = .7
    if damage == "proof":
        expected["gen2_free_roles"]["version"] = 9
    if damage == "write":
        z["write"][70, 8] = .5
    with pytest.raises((ValueError, AssertionError)):
        observe(z, expected, case)


@pytest.mark.parametrize("stratum", ["friction", "friction_reverse"])
@pytest.mark.parametrize("index", range(4))
def test_exact_public_plan_and_panel_binding(monkeypatch, tmp_path, stratum, index):
    # Stop at the manifest boundary. Real plan generation, actor expansion
    # and comparison to the registered eight inputs must all run first.
    labels = {r: None if r == "base" else "dr"+r[3:] if r.startswith("off") else r
              for r in panel.LABELS}
    parents = {name: tmp_path/(name+".npz") for name in labels.values() if name}
    for name, path in parents.items():
        path.write_bytes(name.encode())
    weights = {name: panel.fingerprint(path) for name, path in parents.items()}
    monkeypatch.setattr(roles, "_actors", lambda v: (weights, labels))
    monkeypatch.setattr(roles, "_checkpoint", lambda tag, version, path, pin: {"sha256": pin})
    cases = panel.materialize(stratum)[8*index:8*index+8]
    plan = roles.expand(cases, parents)
    folder = tmp_path/"free"/"plans"
    folder.mkdir(parents=True)
    (folder/"public.json").write_text(json.dumps(cases))
    (folder/"d2.json").write_text(json.dumps(plan))

    def reached_manifest(job):
        assert job == tmp_path/"jobs-free"/"optimized"
        raise FileNotFoundError("manifest")

    monkeypatch.setattr(panel, "verify", reached_manifest)
    args = tmp_path, "free", stratum, index, dict(weights=weights), parents
    with pytest.raises(FileNotFoundError, match="manifest"):
        panel.audit(*args, pitch_feedback=True)
    (folder/"d2.json").write_text(json.dumps(plan[:-1]))
    with pytest.raises(ValueError, match="actor schedule"):
        panel.audit(*args, pitch_feedback=True)
    (folder/"public.json").write_text(json.dumps(cases[::-1]))
    with pytest.raises(ValueError, match="public friction inputs"):
        panel.audit(*args, pitch_feedback=True)
