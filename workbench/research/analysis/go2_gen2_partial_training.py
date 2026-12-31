"""Reconstruct only observed physics. An interrupted episode is never a pass."""
from hashlib import sha256

import numpy as np

from .go2_compound_score import commanded, solver_audit
from .go2_gen2_pair import require


def _hold_loss(z, release):
    """Locate the first <=5 N sample after a four-foot hold was established.

    LoadedFinish still writes position on the triggering tick. The outer
    loop reads the fault on the next sample, before any further motor write.
    """
    w, rows, phases = z["write"], z["rows"], z["stages"]
    n = len(w)
    require(n >= release+26 and phases.shape == (n+1,) and phases[-1] == "zero"
            and rows.shape == (n+1, 59) and w.shape == (n, 19), "invalid hold history")
    positions = np.flatnonzero(w[:, 1] == 1)
    held = np.flatnonzero(phases[:-1] == "hold")
    require(len(positions) and len(held) >= 2 and release+24 <= positions[0] <= held[0]
            and not w[:positions[0], 1].any()
            and np.array_equal(positions, np.arange(positions[0], n))
            and np.array_equal(held, np.arange(held[0], n)), "unverified hold entry")
    loads = rows[held, 10:14]
    require(np.isfinite(loads).all() and (loads >= 0).all()
            and (loads[:-1] > 5.).all() and loads[-1].min() <= 5.,
            "unexplained loss of stand load")
    trace = z["terminal_trace"]
    require(trace.shape == (len(positions)-1, 39) and np.isfinite(trace).all()
            and np.array_equal(trace[:, 0], positions[:-1]), "missing pre-fault damping")
    return dict(hold_tick=int(held[0]), trigger_tick=n-1, loads_n=loads[-1].tolist())


def replay_unloaded_trace(z, ref):
    """Verify the faulting position write separately from the damping prefix."""
    import json
    from .go2_gen2_terminal import replay_trace

    case = json.loads(str(z["case"]))
    require(str(z["fault"]) == "unloaded_stand" and case.get("credit_version") == 3
            and case.get("split") == "train" and case.get("gen2_stage_three") is True,
            "unregistered hold interruption")
    loss = _hold_loss(z, case["n"])
    w, targets = z["write"], z["robust_targets"]
    n = len(w)
    start = loss["hold_tick"]
    # A fault suppresses both trim and terminal damping, but not the actor.
    # Require its sensed loads, nominal reference and actual final motor write.
    require(targets.shape == (n, 50) and z["robust_phase"].shape == (n,)
            and (z["robust_phase"][start:] == "hold").all()
            and z["robust_feedback"].shape == (n, 52)
            and np.array_equal(z["robust_feedback"][start:, 12:16], z["rows"][start:n, 10:14])
            and np.array_equal(targets[-1, :2], [n-1, 1])
            and np.array_equal(targets[-1, 26:38], z["stand"].reshape(12))
            and np.allclose(targets[-1, 38:50], w[-1, 7:], rtol=0, atol=2.e-8),
            "unverified final hold write")
    prefix = {k: z[k] for k in ("case", "rows", "stages", "terminal_trace")}
    prefix.update(write=w[:-1], robust_targets=targets[:-1])
    return replay_trace(prefix, ref)


def prefix_clock(z, case):
    r, w = z["rows"], z["write"]
    n, fault = len(w), str(z["fault"])
    horizon = case["n"] + case["tail"]
    limit = case["training_limit"]
    if case["credit_version"] == 3:
        from ..experiments.go2_gen2_credit_clock import contract
        contract(case)
    fourth = case["credit_version"] == 4
    if fourth:
        from ..experiments.go2_gen2_credit_clock import impact_control, criteria
        impact_control(case, criteria(case))
    require(case["split"] == "train" and case["credit_version"] in (2, 3, 4)
            and 0 < n <= limit <= horizon and (fault or n < horizon or fourth)
            and r.shape == (n+1, 59) and w.shape == (n, 19)
            and z["ms"].shape == (n,5) and np.isfinite(z["ms"]).all() and (z["ms"] >= 0).all()
            and np.isfinite(r).all() and np.isfinite(w).all()
            and np.array_equal(r[:,0], np.arange(n+1))
            and np.array_equal(r[:,56:59], commanded(case,n))
            and all(solver_audit(z,case,w)), "invalid partial training history")
    bad = (r[:,3] < .20) | (abs(np.deg2rad(r[:,4:6])).max(1) > .55)
    flight = np.zeros(n+1, dtype=bool)
    if n >= 9:
        flight[9:] = np.convolve((r[:,10:14].sum(1) < 1.).astype(int), np.ones(10), "valid") == 10
    expected = "lost_support" if flight[-1] else "body_envelope" if bad[-1] else ""
    details = {}
    if case["credit_version"] in (3, 4):
        stages = z["stages"]
        require(stages.shape == (n+1,), "missing partial phase timeline")
        loss = (stages[:-1] == "hold") & (r[:-1, 10:14].min(1) <= 5.)
        if loss.any():
            require(not expected, "ambiguous concurrent safety stops")
            details["hold_loss"] = _hold_loss(z, case["n"])
            expected = "unloaded_stand"
    # Only the registered force branch can spend reserve on a pre-release loss.
    early = fourth and "gen2_impacts" in case and n > case["gen2_impacts"]["events"][0]["start"]
    require(not (bad | flight)[:-1].any() and fault == expected
            and ((n > case["n"] or early) if fault else n == limit), "unexplained interruption")
    if not fault and n == horizon:
        return dict(training_only=True, interrupted=False, promote=False, ticks=n,
                    fault="", status="RECORDED", complete=True)
    return dict(training_only=True, interrupted=True, promote=False, ticks=n,
                fault=fault, status="FAIL" if fault else "TRUNCATED",
                reason=fault or "budget_cut", reached=False, complete=False, **details)


def terminal_impact(clock, geometry, contacts, warm, rows=None):
    """Separate the verified pre-impact prefix from a failed ground strike.

    For a multi-frame strike, excessive tilt must precede first contact.
    Require uninterrupted ground contact until the original protection stop.
    """
    n = clock["ticks"]
    first = geometry["first_bad_sample"] - warm
    count = n-first+1
    require(clock["status"] == "FAIL" and clock["fault"] == "body_envelope"
            and clock["interrupted"] and not clock["promote"]
            and not geometry["bounded"] and 1 < first <= n
            and geometry["violations"]["floor"] == count
            and all(0 <= v <= count for v in geometry["violations"].values())
            and contacts.ndim == 2 and contacts.shape[1] == 3 and len(contacts) > 0
            and np.isfinite(contacts).all() and np.all(contacts[:,1] == 0)
            and np.array_equal(np.unique(contacts[:,0]), np.arange(first-1,n)),
            "invalid geometry before interruption")
    if count > 1:
        require(rows is not None and len(rows) == n+1, "missing pre-impact state")
        angles = rows[first-1:, 4:6]
        # The floor sees the inclination of the body normal. The independent
        # protection stop still uses the largest Euler component (prefix_clock).
        normal_z = np.prod(np.cos(np.deg2rad(angles[0])))
        peak = np.max(np.abs(angles), axis=1)
        require(normal_z <= np.cos(np.deg2rad(30.)) and np.all(np.diff(peak) > 0),
                "unexplained pre-stop contact")
    return dict(tick=n, first_impact=first, verified_through=first-1,
                geometry=geometry, contacts=contacts.tolist(), status="FAIL")


def tracking_loss_after_tilt(clock, geometry, contacts, warm, rows, err):
    """Record a failed carry after the loaded roll/pitch limit was already lost."""
    n = clock["ticks"]
    first = geometry["first_bad_sample"] - warm
    require(clock["status"] == "FAIL" and clock["fault"] == "body_envelope"
            and clock["interrupted"] and not clock["promote"]
            and not geometry["bounded"] and 1 < first <= n
            and rows.shape == (n+1,59) and not len(contacts)
            and err.shape == (n,12) and np.isfinite(err).all(),
            "unverified arm deviation")
    mask = (err[:,0] > .001) | (err[:,1:].max(1) > .015)
    peak = abs(rows[first-1:,4:6]).max(1)
    # At the protection sample an encoder can miss its command while the
    # cylinder remains within every contact gap. Keep this a failed episode.
    violations = geometry["violations"]
    final_arm_only = (first == n and peak[0] > 30.
                      and violations == dict(other=0, body=0, floor=0, contact=0, arm=1))
    require((final_arm_only or violations == dict(other=0, body=0, floor=0, contact=1, arm=1))
            and np.array_equal(np.flatnonzero(mask)+1, [first])
            and peak[0] > 15. and np.all(np.diff(peak) > 0)
            and np.deg2rad(peak[-1]) > .55,
            "arm deviation precedes loss of balance or lacks protection")
    return dict(tick=n, first_deviation=first, verified_through=first-1,
                geometry=geometry, deviation=err[first-1].tolist(), status="FAIL")


def terminal_clearance(clock, geometry, contacts, warm, rows):
    """The 20 mm exclusion zone can be breached without touching the floor."""
    n = clock["ticks"]
    require(clock["status"] == "FAIL" and clock["fault"] == "body_envelope"
            and clock["interrupted"] and not clock["promote"]
            and not geometry["bounded"] and geometry["first_bad_sample"] == warm+n
            and geometry["violations"] == dict(other=0, body=0, floor=1, contact=0, arm=0)
            and 0. < geometry["floor_min_mm"] <= 20. and not len(contacts)
            and n > 1 and rows.shape == (n+1,59)
            and 30. < abs(rows[-2,4:6]).max() <= np.rad2deg(.55)
            and abs(rows[-1,4:6]).max() > np.rad2deg(.55),
            "unverified floor clearance loss")
    return dict(tick=n, verified_through=n-1, geometry=geometry, status="FAIL")


def partial_load(z, case, base):
    """Check the certified path and every actually delivered sample, including settling."""
    from .go2_gen2_calibration import verify_inertials
    from .go2_gen2_held import MODEL, evaluate_frames
    from .go2_gen2_motionload import support
    from .go2_gen2_walk_support import intervention
    from ..experiments.go2_gen2_carry import commanded_path
    import json

    cfg = case["gen2_carry"]
    approval = cfg["certificate"]
    warm, steps = case.get("settle",180), len(z["write"])
    size = warm + steps + 1
    target = commanded_path(case)
    require(case["split"] == "train" and (str(z["fault"]) or steps < case["n"]+case["tail"])
            and str(z["held_model"]) == cfg["expected"]["model_sha256"]
            and target.shape == (warm+case["n"]+case["tail"]+1,4)
            and len(target) == approval["path_samples"]
            and sha256(target.tobytes()).hexdigest() == approval["path_sha256"]
            and approval["model_sha256"] == sha256(MODEL.read_bytes()).hexdigest()
            and approval["continuous_3d_pass"] is True and approval["preparation_pass"] is True
            and np.array_equal(z["held_ticks"],np.arange(size)-warm), "invalid held prefix")
    info = dict(mass=z["g2_mass"], links=z["links"], arm_names=z["arm_joint_names"],
                centers=z["held_centers"], tensors=z["held_tensors"], live=z["held_live"],
                case=json.dumps(cfg))
    _, _, _, extra = verify_inertials(info,base,cfg)
    geometry = evaluate_frames(z,cfg,size,walking=True,targets=target[:size])
    impact = loss = clearance = None
    if not geometry["bounded"]:
        require(case.get("dynamic"), "invalid static geometry before interruption")
        clock = prefix_clock(z, case)
        if geometry["violations"]["floor"] and not len(z["domain_contacts"]):
            clearance = terminal_clearance(clock,geometry,z["domain_contacts"],warm,z["rows"])
        elif geometry["violations"]["floor"]:
            impact = terminal_impact(clock, geometry, z["domain_contacts"], warm, z["rows"])
        else:
            errors = abs(z["arm_measured"]-np.repeat(target[warm+1:size],[1,1,5,5],axis=1))
            loss = tracking_loss_after_tilt(clock,geometry,z["domain_contacts"],warm,z["rows"],errors)
            end = warm + loss["first_deviation"]
            prefix = dict(arm_joint_names=z["arm_joint_names"], links=z["links"],
                          held_samples=z["held_samples"][:end])
            require(evaluate_frames(prefix,cfg,end,walking=True,targets=target[:end])["bounded"],
                    "unverified held prefix")
    if case.get("dynamic"):
        for key in ("frictionloss","damping"):
            info[key] = base["resistance"][key]
        effort = support(z,case,info)
        target = target[warm+1:size]
        np.testing.assert_array_equal(z["arm_target"], target)
        err = abs(z["arm_measured"]-np.repeat(target,[1,1,5,5],axis=1))
        if impact or loss:
            np.testing.assert_array_equal(z["arm_measured"], z["held_samples"][warm+1:,:12])
        before = err[:(impact or loss)["verified_through"]] if impact or loss else err
        require(effort["readback"] and err.shape == (steps,12) and np.isfinite(err).all()
                and (impact is not None or not len(z["domain_contacts"]))
                and before[:,0].max() <= .001 and before[:,1:].max() <= .015, "arm prefix mismatch")
    else:
        effort = intervention(z,case,info)
        require(effort["readback_confirmed"], "static support mismatch")
    return dict(arm=effort, load_kg=extra, plant_sha256=str(z["held_model"]),
                bounded=False, prefix_verified=True, observed_ticks=steps,
                **({"clearance_loss": clearance} if clearance else {}),
                **({"tracking_loss": loss} if loss else {}),
                **({"terminal_impact": impact} if impact else {}))
