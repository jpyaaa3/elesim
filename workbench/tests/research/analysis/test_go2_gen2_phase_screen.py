"""Practice-only checks on signed post-step arm records and paired decisions."""
from copy import deepcopy
import json

import numpy as np
import pytest

from workbench.research.analysis import go2_gen2_phase_screen as audit
from workbench.research.analysis.go2_compound_audit import measured_stop
from workbench.research.experiments import go2_gen2_phase_roles as roles
from workbench.tests.research.support.go2_gen2_phase_fixture import registered_inputs
from workbench.tests.research.analysis.test_go2_gen2_functional_stop import REF
from workbench.tests.research.analysis.test_go2_gen2_phase_motion import record


@pytest.fixture(scope="module")
def sources():
    return {(c["seed"], c["key"]): c for c in registered_inputs()}


@pytest.fixture
def trial(sources, monkeypatch):
    # Checkpoint bytes and filmed link gravity have their own verifiers.
    monkeypatch.setattr(roles, "_checkpoint", lambda tag, ver, path, pin:
                        dict(mode="gen2", path=path, sha256=pin))
    monkeypatch.setattr(audit.arm, "filmed_gravity", lambda *args: None)
    src = sources[226101, "WQ"]
    actor = "dr226102"
    case = dict(src, gen2_screen=actor, name=actor+"-"+src["name"],
                robust=dict(mode="gen2", path="test", sha256=roles.WEIGHTS[actor]))

    def make(stop=None):
        z = record(src, stop)
        z.update(case=np.array(json.dumps(dict(case, boot=True))),
                 rl_checkpoint=roles.WEIGHTS[actor],
                 source=np.tile([2, 0, -1, -1, -1, 0, 0], (len(z["write"]), 1)))
        z["rows"][:, 9] = measured_stop(z["rows"], REF)
        return z
    return src, case, make


def test_measure_file_uses_the_logged_encoders_and_two_stand_masks(trial, tmp_path, monkeypatch):
    src, case, make = trial
    z = make()
    z["rows"][-102:-97, 20] = .06
    z["rows"][:, 9] = measured_stop(z["rows"], REF)
    cmd, env = audit.check_condition(src, case, tail=300)
    raw = dict(command_hash=cmd, environment_hash=env, initial_hash="c"*64, profile="random",
               criteria_version=2, release=src["n"], ticks=len(z["write"]), fault="",
               violations=[(src["n"]+201, "home100"), (src["n"]+199, "stand_revoked")],
               status="FAIL", independent=True, solver_free=True, windows=[], tracking_error=4.)
    monkeypatch.setattr(audit, "rescore", lambda *args, **kwargs: raw)
    path = tmp_path / (case["name"]+".npz")
    np.savez(path, **z)
    pin = audit.fingerprint(path)
    r = audit.measure_file(case, path, sha256=pin, registered=src, stand=REF)
    assert r["walking"]["success"] and not r["walking"]["official_motion_pass"]
    assert r["stop"]["functional"]["tail"] == 300 and r["stop"]["strict"]["tail"] == 97
    partial = audit.screen({case["name"]: json.loads(json.dumps(r, allow_nan=False))})
    assert partial["status"] == "HOLD" and len(partial["missing"]) == 15
    wq = partial["actors"]["dr226102"]["overlap"]["WQ"]
    assert wq["state"] == "delivered" and wq["four_axis"] and wq["during_brake"]
    assert wq["dispatch"] == 516 and wq["ramp_ticks"] == 22
    with pytest.raises(ValueError, match="changed phase790 result"):
        audit.measure_file(case, path, sha256="0"*64, registered=src, stand=REF)
    with pytest.raises(ValueError):
        audit.measure_file(case, path, sha256=pin, registered=dict(src, n=512), stand=REF)


def test_protection_before_arm_crossing_is_distinct_from_invalid_record(trial):
    src, case, make = trial
    z = make(500)
    z["rows"][-10:, 10:14] = 0.
    z["rows"][:, 9] = measured_stop(z["rows"], REF)
    z["gen2_reaction"][-10:, :, 2] = 0.
    z["fault"] = np.array("lost_support")
    r = audit.measure(case, z, sha256="c"*64, registered=src, stand=REF)
    item = audit.screen({case["name"]: r})
    assert item["protected"] == {case["name"]: "lost_support"}
    assert not item["actors"]["dr226102"]["overlap"]["WQ"]["during_brake"]
    assert not item["collect_controls"]
    del z["arm_measured"]
    with pytest.raises(ValueError):
        audit.measure(case, z, sha256="c"*64, registered=src, stand=REF)


def test_hold_protection_needs_the_loaded_prefix_and_faulting_write(trial):
    src, case, make = trial
    z = make(756)
    z.update(fault=np.array("unloaded_stand"), robust_feedback=np.zeros((756, 52)),
             robust_targets=np.zeros((756, 50)), stand=np.zeros(12))
    z["stages"][-12:-1] = "hold"
    z["stages"][-1] = "zero"
    z["rows"][-2, 10] = 1.
    z["gen2_reaction"][-2, 0, 2] = 1.
    z["rows"][:, 9] = measured_stop(z["rows"], REF)
    z["robust_feedback"][:, 12:16] = z["rows"][:-1, 10:14]

    def result():
        r = audit.measure(case, z, sha256="d"*64, registered=src, stand=REF)
        return audit.screen({case["name"]: r})
    assert result()["protected"][case["name"]] == "unloaded_stand"
    z["robust_feedback"][-1, 12] = 50.
    assert result()["held"][case["name"]] == "unverified_interruption"


def sign(row):
    row.pop("evidence_sha256", None)
    row["evidence_sha256"] = audit.digest(row)
    return row


def panel(sources, controls=False):
    records = {}
    for seed, key in roles.ROWS:
        overlap = (seed, key) in roles.BATCHES["overlap"]
        if not controls and not overlap:
            continue
        src = sources[seed, key]
        crossing = dict(before_ticks=int(overlap), after_ticks=int(overlap), continuous=overlap)
        exposure = dict(measured_crossing=crossing, outward=dict(all_following=200),
                        returning=dict(all_following=200))
        motion = dict(key=key, scene=src["scene"], exposure=exposure, simultaneous=True,
                      overlap_planned=overlap, motion_verified=True, reached=True,
                      axes={str(i): dict(reached=True) for i in range(4)},
                      brake_clock=dict(dispatch=src["n"]+1),
                      active_ramp=dict(all_following=22 if overlap else 0), braking_overlap=overlap)
        stop = dict(complete=True, functional=dict(ok=True), strict=dict(ok=False),
                    ticks=src["n"]+300, fault="", tilt=11.,
                    final_writer=dict(owner=2, tick=src["n"]+299, non_single=dict(ticks=0)))
        for actor, pin in roles.WEIGHTS.items():
            name = actor+"-"+src["name"]
            walk = dict(initial="a"*64, command_hash="b"*64, environment_hash="c"*64, stable=True, success=True)
            records[name] = sign(dict(actor=actor, seed=seed, weight=pin, public_sha256=roles.ROWS[seed, key],
                                      name=name, sha256=audit.digest(name), motion=deepcopy(motion),
                                      stop=deepcopy(stop), walking=walk, hold_loss=False))
    return records


@pytest.mark.parametrize("controls", [False, True])
def test_same_eight_directions_for_both_actors(sources, controls):
    d = audit.screen(panel(sources, controls))
    assert d["status"] == ("OBSERVED" if controls else "PENDING")
    assert d["collect_controls"] is not controls
    assert not d["promote"] and not d["training"]
    for a in d["actors"].values():
        assert len(a["overlap"]) == a["counts"]["during_brake"] == 8
        assert a["counts"]["four_axis"] == a["counts"]["functional"] == (16 if controls else 8)
        assert a["counts"]["precise"] == 0


@pytest.mark.parametrize("problem", ["missing_actor", "unknown_fault", "dispatch", "partial_axes",
                                     "missing_walking", "writer", "injection"])
def test_incomplete_exposure_cannot_open_controls(sources, problem):
    batch = panel(sources)
    r = next(iter(batch.values()))
    if problem == "missing_actor":
        del batch[r["name"]]
    elif problem == "unknown_fault":
        r["stop"].update(complete=False, fault="unknown")
    elif problem == "dispatch":
        r["motion"].update(braking_overlap=False, active_ramp=None, brake_clock=None)
    elif problem == "partial_axes":
        r["motion"]["axes"]["3"]["reached"] = r["motion"]["reached"] = False
    elif problem == "missing_walking":
        r["walking"] = None
    elif problem == "writer":
        r["stop"]["final_writer"]["owner"] = 1
    else:
        r["motion"]["motion_verified"] = False
    sign(r)
    d = audit.screen(batch)
    assert d["status"] == "HOLD" and not d["collect_controls"]


@pytest.mark.parametrize("problem", ["duplicate", "initial", "altered", "role", "source"])
def test_substitution_rejected(sources, problem):
    batch = panel(sources)
    a, b = list(batch.values())[:2]
    if problem == "duplicate":
        a["sha256"] = b["sha256"]
    elif problem == "initial":
        a["walking"]["initial"] = "f"*64
    elif problem == "role":
        a["weight"] = b["weight"]
    elif problem == "source":
        a["public_sha256"] = "1"*64
    else:
        a["stop"]["tilt"] = 13.
    if problem != "altered":
        sign(a)
    with pytest.raises(ValueError):
        audit.screen(batch)


def test_safety_and_tracking_remain_separate(sources):
    batch = panel(sources)
    a, b = list(batch.values())[::2][:2]
    a["walking"]["success"] = False
    sign(a)
    assert audit.screen(batch)["collect_controls"]
    b["walking"]["success"] = False
    sign(b)
    assert audit.screen(batch)["status"] == "FAIL"
    b["walking"]["success"] = True
    sign(b)
    a["stop"]["functional"]["ok"] = False
    sign(a)
    assert audit.screen(batch)["status"] == "FAIL"


def test_known_protection_stops_panel_even_when_other_rows_succeed(sources):
    batch = panel(sources)
    row = next(iter(batch.values()))
    row["stop"].update(complete=False, fault="body_envelope", worst_tilt_tick=row["stop"]["ticks"],
                       tilt=32., low_body={"first_tick": None})
    sign(row)
    d = audit.screen(batch)
    assert d["status"] == "FAIL" and not d["collect_controls"]
    assert d["protected"] == {row["name"]: "body_envelope"}
