"""Synthetic replay tests. No simulator dispatch or development selection."""
import json

import numpy as np
import pytest

from workbench.research.analysis import go2_gen2_surface_field_audit as audit


def _input(mode, role):
    case = dict(name="scene", scene="f"*64, n=400, tail=300, stratum=audit.STRATUM)
    if mode == "G":
        case.update(gen2_grip_sweep=True)
    if mode == "free":
        case.update(stratum="friction_reverse", switch=[[120, [0., .35, -.8]]])
    expected = dict(case, gen2_screen=role, name=role+"-scene")
    z = dict(case=json.dumps(dict(expected, boot=True)), timing=np.zeros((700, 4)),
             solver_meta="{}", fault="", write=np.zeros((700, 19)))
    if role != "base":
        z["robust_targets"] = np.zeros((700, 50))
    return z, expected, case


@pytest.mark.parametrize("role", sorted(audit.LABELS))
def test_gripper_replays_authenticated_roles(monkeypatch, tmp_path, role):
    z, expected, case = _input("G", role)
    actor = "dr"+role[3:] if role.startswith("off") else role
    calls = []
    def check_actor(trace, path, feet):
        assert trace is z and path == tmp_path/actor and feet == "independent"
        calls.append(role)
    def grip(row, trace, *, pitch_feedback):
        assert row is expected and pitch_feedback and trace is z
        return dict(bounded=True)
    monkeypatch.setattr(audit, "replay", check_actor)
    monkeypatch.setattr(audit, "field_observation", grip)
    monkeypatch.setattr(audit, "check", lambda z, ref: "trim")
    monkeypatch.setattr(audit, "tracking", lambda z, case: "speed")
    monkeypatch.setattr(audit, "replay_trace", lambda z, ref: "stopped")
    result = audit._observe(z, expected, case, role, {"feet": "independent"},
                            {actor: tmp_path/actor}, None, True)
    assert result == dict(bounded=True, trim="trim", tracking="speed", damping="stopped")
    assert calls == ([] if role == "base" else [role])


@pytest.mark.parametrize("changed", ["role", "boot", "solver", "clock", "passive", "metadata"])
def test_reject_misattributed_control(changed):
    z, expected, case = _input("G", "base")
    if changed == "role":
        expected["gen2_screen"] = "dr226101"
    elif changed == "boot":
        z["case"] = json.dumps(expected)
    elif changed == "solver":
        z["timing"][8, 1] = .001
    elif changed == "clock":
        z["timing"] = z["timing"][:-1]
    elif changed == "metadata":
        z["solver_meta"] = '{"mode":"mppi"}'
    else:
        z["robust_targets"] = np.zeros((700, 50))
    with pytest.raises(ValueError, match="role"):
        audit._observe(z, expected, case, "base", {}, {}, None, False)


def test_enclosure_geometry_receives_authorized_row(monkeypatch):
    z, expected, case = _input("H", "base")
    def measure(trace, row, role, ref, paths, calibration):
        assert row is expected and calibration == "D100" and role == "base"
        return dict(bounded=True)
    monkeypatch.setattr(audit, "_measure", measure)
    monkeypatch.setattr(audit, "verify_servo", lambda z, pitch_feedback: dict(enabled=pitch_feedback))
    monkeypatch.setattr(audit, "exposure", lambda z, row: dict(reached=False, complete=True))
    row = audit._observe(z, expected, case, "base", {}, {}, "D100", False)
    assert row["held_bounded"] and not row["bounded"] and not row["servo"]["enabled"]


def test_unloaded_reversal_uses_its_own_reference(monkeypatch):
    z, expected, case = _input("free", "off226101")
    def measure(trace, row, original, role, stand, paths, empty, pitch):
        assert (row is expected and original is case and not pitch
                and empty == "empty" and stand == "stand")
        return {"observed": original["switch"][0][0]}
    monkeypatch.setattr(audit, "_observation", measure)
    assert audit._observe(z, expected, case, "off226101", "stand", {}, "empty", False) == {
        "observed": 120}


def test_fault_does_not_gain_extra_stand_ticks():
    z = {"rows": np.zeros((71, 59))}
    z["rows"][65:, 9] = 1
    assert audit._stand(z, 65) == (True,)*5
    assert audit._stand(z, 70) == ()
    z["rows"][-1, 9] = np.nan
    with pytest.raises(ValueError):
        audit._stand(z, 65)


def _scores():
    cases = [dict(name=f"s{i}", n=400, tail=300, stratum="friction",
                  gen2_surface={"before": .7, "after": .7}) for i in range(8)]
    flags = {}
    records = {}
    for ix, role in enumerate(sorted(audit.LABELS)):
        group = records[role] = {}
        for j, case in enumerate(cases):
            ground = dict(surface=case["gen2_surface"], ticks=700, complete=True,
                          reached=True, fault="", boundary=False)
            servo = dict(torque_ticks=420, position_ticks=280, max_error_Nm=0.,
                         residual_position_ticks=0, residual_torque_ticks=0)
            name = case["name"]
            group[name] = dict(sha256=f"{ix*8+j:064x}", ticks=700, release=400,
                               initial_hash="1"*64, environment_hash="2"*64, command_hash="3"*64,
                               criteria_version=2, profile="random", independent=True, solver_free=True,
                               passed=True, status="PASS", roll=8., pitch=6., final_hold=100,
                               transport=dict(bounded=True, ground=ground, servo=servo), reached=True, fault="")
            flags[name, role] = (False,)*200+(True,)*100
    return cases, records, flags


def test_replay_stand_order_is_independent_of_role_iteration():
    cases, records, flags = _scores()
    for scores in (records, dict(reversed(list(records.items())))):
        for item in audit._observations(cases, scores, flags):
            assert list(item.scores) == list(item.stand) == sorted(records)


def test_preserve_all_roles_and_pre_expansion_case():
    cases, records, flags = _scores()
    obs = audit._observations(cases, records, flags)
    assert len(obs) == 8
    for item, before in zip(obs, cases, strict=True):
        assert item.case == before and set(item.scores) == set(item.stand) == audit.LABELS
        assert all(len(mask) == 300 for mask in item.stand.values())


@pytest.mark.parametrize("change", ["drop", "reuse", "short", "off", "solver", "floor"])
def test_no_missing_or_unmatched_physics(change):
    cases, records, flags = _scores()
    r = records["off226101"]["s1"]
    if change == "drop":
        del records["nom226102"]["s3"]
    elif change == "reuse":
        r["sha256"] = records["base"]["s1"]["sha256"]
    elif change == "short":
        flags["s2", "dr226102"] = (True,)*100
    elif change == "off":
        r["transport"]["servo"]["residual_torque_ticks"] = 1
    elif change == "solver":
        records["dr226102"]["s1"]["solver_free"] = False
    else:
        r["transport"]["ground"]["surface"] = {"before": .8, "after": .8}
    with pytest.raises(ValueError):
        audit._observations(cases, records, flags)


def test_g_and_h_cannot_share_an_assembly(monkeypatch):
    batch = next(b for b in audit.batches() if b.stratum == audit.STRATUM and b.index == 0)
    mock = dict(expected=dict(mode="G", payload=dict(mass_kg=.375)))
    monkeypatch.setattr(audit, "common_plant", lambda plan: mock)
    plan = [dict(gen2_grip_sweep=True) for _ in range(72)]
    assert audit._assembly(batch, plan) == "G"
    plan[-1].clear()
    with pytest.raises(ValueError, match="assembly"):
        audit._assembly(batch, plan)
