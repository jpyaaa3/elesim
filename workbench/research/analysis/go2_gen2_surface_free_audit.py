"""Replay public v15 friction panels under static Home gravity compensation.

Reversals have a command tick, a fresh CTS dispatch and a measured velocity
response. Keep those observations separate from material coverage and from
the existing v2 motion verdict. No held-out input or promotion is used.
"""
from pathlib import Path

import numpy as np

from .go2_gen2_credit import compare
from .go2_gen2_screen import NATIVE, STAND, verify
from .go2_gen2_stage_two_admission import LABELS, _batch_inputs
from .go2_gen2_stage_two_replay import _measure
from .go2_gen2_surface_probe import baseline
from .go2_gen2_surface_role_audit import _receipt
from .go2_gen2_surface_servo import verify_servo
from .go2_gen2_surface_timing import timing
from .go2_robust_acceptance_registry import ID, digest, fingerprint, parse, read, require
from ..support.go2_gen2_surface_unloaded import STRATA, materialize


def _observation(z, expected, case, role, stand, parents, empty, pitch_feedback):
    """Bind the surface proof to the expanded case and replay static support."""
    costs = z["timing"]
    require(("robust_targets" in z) == (role != "base") and parse(str(z["solver_meta"])) == {}
            and costs.shape == (len(z["write"]), 4) and np.isfinite(costs).all()
            and (costs >= 0).all() and not costs[:, 1].any(), "different actor or solver execution")
    events = timing(z, expected)
    # Unlike a moving carriage, the fixed arm uses the unloaded gravity
    # calibration. This replays the leg and arm outputs, including OFF.
    measured = _measure(z, case, role, stand, parents, empty)
    servo = verify_servo(z, pitch_feedback=pitch_feedback)
    ground = events["ground"]
    require(measured["bounded"] is True and measured["support"]["readback_confirmed"] is True
            and ground["ticks"] == servo["torque_ticks"] + servo["position_ticks"]
            and ("switch" in case) == (events["reverse"] is not None), "unverified surface delivery")
    if role == "base" or role.startswith("off"):
        require(servo["residual_torque_ticks"] == servo["residual_position_ticks"] == 0,
                "unexpected residual on ablated control")
    return dict(measured, **events, servo=servo, bounded=ground["reached"] and ground["complete"])


def _timing(rows):
    """Count every attempted scene, including unobserved switches and aborts."""
    switches = {}
    for key, row in rows.items():
        transport = row["transport"]
        ground = transport["ground"]
        require(row["criteria_version"] == 2 and row["profile"] == "random"
                and row["solver_free"] is row["independent"] is True
                and row["ticks"] == ground["ticks"] and row["fault"] == ground["fault"]
                and row["reached"] is transport["bounded"] is (ground["reached"] and ground["complete"])
                and row["passed"] is (row["status"] == "PASS" and row["reached"]),
                "inconsistent unloaded motion verdict")
        if transport["reverse"] is not None:
            switches[key] = transport["reverse"]
    return dict(executed=len(rows), passed=sum(x["passed"] for x in rows.values()),
                exposed=sum(x["reached"] for x in rows.values()),
                failures=[k for k, x in rows.items() if not x["passed"]],
                unexposed=[k for k, x in rows.items() if not x["reached"]],
                faults={k: x["fault"] for k, x in rows.items() if x["fault"]},
                boundaries=sum(x["transport"]["ground"]["boundary"] for x in rows.values()),
                loaded_crossings=sum(bool(x["transport"]["transitions"]) for x in rows.values()),
                reversals=len(switches), observed=sum(r["command_observed"] for r in switches.values()),
                dispatched=sum(r["dispatch_tick"] is not None for r in switches.values()),
                sign_changed=sum(r["response_tick"] is not None for r in switches.values()),
                latency_ms={k: r["latency_ms"] for k, r in switches.items()})


def audit(root, trial, stratum, index, device, parents, *, pitch_feedback):
    """Audit one complete eight-direction panel with all nine physical roles."""
    from ..experiments.go2_gen2_surface_free_roles import expand

    require(isinstance(trial, str) and ID.fullmatch(trial) and stratum in STRATA
            and type(index) is int and 0 <= index < 4 and type(pitch_feedback) is bool,
            "invalid public friction panel")
    root = Path(root)
    folder = root/trial/"plans"
    public, target = folder/"public.json", folder/"d2.json"
    cases = materialize(stratum)[index*8:index*8+8]
    require(not public.is_symlink() and digest(read(public)) == digest(cases),
            "unexpected public friction inputs")
    plan = expand(cases, parents)
    expanded = {c["name"]: c for c in plan}
    require(len(plan) == len(expanded) == 72
            and set(expanded) == {r+"-"+c["name"] for r in LABELS for c in cases}
            and not target.is_symlink() and digest(read(target)) == digest(plan),
            "different public actor schedule")
    pin = fingerprint(target)
    weights = {k: fingerprint(Path(p)) for k, p in parents.items()}
    require(weights == device["weights"], "different surface actors")
    job = root/("jobs-"+trial)/"optimized"
    manifest = verify(job)
    physical = _batch_inputs(manifest, device, pin)
    pose = "elesim_sim/robot/go2/home_gait/loaded_stand.npz"
    require(physical == device["screen_bundle"] and manifest["inputs"]["sim_source"][pose]["sha256"] == STAND
            and NATIVE in read(job/"work/trials/engine.json").values(), "different public surface plant")
    _receipt(job, plan, manifest)
    _, empty = baseline(root)

    def transport(z, case, role, ref):
        expected = expanded[role+"-"+case["name"]]
        return _observation(z, expected, case, role, ref, parents, empty, pitch_feedback)

    result = compare(root, trial, weights, transport, previous=True)
    require(result["plan"] == pin and set(result["records"]) == {stratum}, "different friction replay")
    records = result["records"][stratum]
    require(set(records) == LABELS and all(set(r) == {c["name"] for c in cases} for r in records.values()),
            "incomplete public friction replay")
    result["records"][stratum] = dict(sorted(records.items()))
    result.update(bundle=physical, version=15, panel=index, stratum=stratum, training=False,
                  promote=False, public_only=True, analysis_only=True,
                  timing={role: _timing(records[role]) for role in sorted(records)})
    return result
