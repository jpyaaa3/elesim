"""Audit public impact pairs and verify registered training prefixes before fitting."""
import json
import numpy as np

if __package__:
    from .go2_gen2_impact_readback import verify_pair, _verify_prefix
    from ..experiments.go2_gen2_impact_credit import ImpactCredit
    from ..experiments.go2_repair_reward import speeds
    from ..experiments.go2_robust_reward import reward
    from ..support.go2_gen2_criteria import RANDOM
else:
    from go2_gen2_impact_readback import verify_pair, _verify_prefix
    from go2_gen2_impact_credit import ImpactCredit
    from go2_repair_reward import speeds
    from go2_robust_reward import reward
    from go2_gen2_criteria import RANDOM


def measured_reward(trace, plain):
    case = json.loads(str(trace["case"]))
    if (case.get("path") != "D2" or case.get("push") or case.get("events")
            or case.get("split") == "train" or case.get("robust", {}).get("mode") != "gen2"
            or str(trace["fault"]) or str(plain["fault"])):
        raise ValueError("requires completed public D2 impact pair")
    spec = case["robust"]
    if not spec.get("sha256") or str(trace["rl_checkpoint"]) != spec["sha256"]:
        raise ValueError("changed checkpoint")
    report, = verify_pair(trace, plain)
    if not (report["complete_impulse"] and report["observed_recovery"]):
        raise ValueError("missing measured recovery")
    for field in ("robust_targets", "robust_phase", "rl_checkpoint", "motor"):
        if not np.array_equal(trace[field], plain[field]):
            raise ValueError("changed replay " + field)
    clock = ImpactCredit.from_readback(case, (report["start"], report["recovery_end"]))
    return score_record(clock, plain)


def score_record(clock, record):
    """Score only the unhooked motor history. This does not grant training or promotion."""
    n = clock.release + RANDOM.tail
    rows, target, writes = record["rows"], record["robust_targets"], record["write"]
    if (len(writes) != n or not np.all(writes[:, 0] == 1.) or writes[:, 2:7].any()
            or not np.array_equal(target[:, 0], np.arange(n))):
        raise ValueError("incomplete motion or intervention")
    values = reward(rows, record["knee_z"], target, fault=False, horizon=n,
                    placement_phases=record["robust_phase"], rules=RANDOM, window_credit=clock)
    if not np.isfinite(values).all():
        raise ValueError("nonfinite impact reward")
    v = speeds(rows)
    changes = [a for a, _ in clock.motion.commands] + [clock.release]
    payments = [item for a, b in zip(changes, changes[1:])
                for item in clock.payments(a, b, v, RANDOM)]
    if sorted(item.tick+1 for item in payments) != sorted(b for _, b in clock.windows):
        raise ValueError("missing measured window")
    return dict(reward=float(values.sum()), tilt_ok=clock.tilt_ok(rows, RANDOM),
                windows=clock.windows, payments=[vars(m) for m in payments],
                training=False, promote=False)


def ground_prefix(case, z, steps):
    """Independent check before fitting, including signed controls and partial runs."""
    if __package__:
        from ..experiments.go2_compound_matrix import velocity
    else:
        from go2_compound_matrix import velocity
    rows = z["rows"]
    mu = np.asarray(z.get("mu"))
    if (rows.shape != (steps+1, 59) or not np.array_equal(rows[:,0], np.arange(steps+1))
            or not np.isfinite(rows).all() or mu.shape != (4,)
            or not np.allclose(mu, .8, rtol=0., atol=1.e-6)
            or not np.all(rows[:case["n"],56:] == velocity(case["key"]))
            or rows[case["n"]:,56:].any()):
        raise ValueError("different impact command or settling friction")
    if "gen2_surface" not in case:
        if "gen2_material" in z or "gen2_reaction" in z:
            raise ValueError("unexpected split readback")
        return None
    # World Y at the beginning of tick k selects the coefficient. The
    # independent reaction from that step belongs to observation k+1.
    spec = case["gen2_surface"]
    side = rows[:-1,45:56:3] >= 0.
    expected = np.where(side, spec["after"], spec["before"])
    material = np.asarray(z.get("gen2_material"))
    reaction = np.asarray(z.get("gen2_reaction"))
    if (spec["normal"] != [0., 1.] or spec["offset_m"] != 0.
            or material.shape != (steps,4) or reaction.shape != (steps,4,3)
            or not np.isfinite(reaction).all() or (reaction[:,:,2] < 0.).any()
            or not np.allclose(material, expected, atol=1.e-7, rtol=1.e-6)
            or not np.allclose(reaction[:,:,2], rows[1:,10:14], atol=1.e-4, rtol=1.e-5)):
        raise ValueError("different split material or reaction")
    loaded = (reaction[:,:,2] > 5.) & (rows[:-1,0] < case["n"])[:,None]
    mask = np.logical_or.reduce([loaded[:,i] & loaded[:,j] & (side[:,i] != side[:,j])
                                 for i in (0,2) for j in (1,3)])
    return dict(simultaneous_ticks=int(mask.sum()), reached=bool(mask.any() and loaded.any(axis=0).all()))


def arm_prefix(case, z, clock, steps):
    """Check the executed prefix even if the sample budget ends mid-pulse."""
    if __package__:
        from ..experiments.go2_gen2_impact_credit import verify_arm_window
        from .go2_gen2_impact_timing import arm_motion
    else:
        from go2_gen2_impact_credit import verify_arm_window
        from go2_gen2_impact_timing import arm_motion
    verify_arm_window(case, clock)
    q = np.asarray(case["gen2_probe"]["q"])
    expected = q[np.minimum(np.arange(steps), len(q)-1)]
    required = ("arm_measured", "arm_target", "arm_tracking_ok", "domain_contacts", "g2_motion")
    if (not all(k in z for k in required) or not np.array_equal(z["arm_target"], expected)
            or z["arm_measured"].shape != (steps, 12) or not z["arm_tracking_ok"]
            or len(z["domain_contacts"]) or z["g2_motion"].shape != (steps, 3)
            or not np.array_equal(z["g2_motion"][:, 0], np.arange(steps))):
        raise ValueError("missing moving arm history")
    error = abs(z["arm_measured"]-np.repeat(expected, [1,1,5,5], axis=1))
    if not np.isfinite(error).all() or error[:,0].max() > .001 or error[:,1:].max() > .015:
        raise ValueError("unverified arm tracking")
    start, end = clock.onset, min(steps, clock.deadline-50)
    if end <= start:
        return None
    report = arm_motion(z, start, end, steps)
    active = np.ptp(q, axis=0) > 0
    if (report["prescribed"] != end-start
            or np.any(np.asarray(report["following_ticks"])[active] == 0)):
        raise ValueError("no measured arm motion during impact")
    return report


def training_prefix(expected, z, *, audit_overlap=False):
    """Audit the measured part of a registered stage-four training trial before fitting."""
    c = json.loads(str(z["case"]))
    if (c != expected or c.get("split") != "train" or c.get("path") != "D2"
            or "train_block" not in c or c.get("credit_version") != 4 or "gen2_impacts" not in c
            or c.get("credit_mode") != "same_tick" or c.get("push") or c.get("events")
            or c.get("robust", {}).get("mode") != "gen2"
            or not c["robust"].get("sha256") or str(z["rl_checkpoint"]) != c["robust"]["sha256"]):
        raise ValueError("unregistered impact training input")
    if "gen2_stage_four" in c or "train_parent" in c:
        if __package__:
            from ..experiments.go2_gen2_credit_clock import impact_control
        else:
            from go2_gen2_credit_clock import impact_control
        impact_control(c, RANDOM)
    clock = ImpactCredit.planned(c)
    horizon = clock.release + RANDOM.tail
    limit = c.get("training_limit", horizon)
    writes = z["write"]
    steps = len(writes)
    fault = bool(str(z["fault"]))
    if (type(limit) is not int or not 0 < steps <= limit <= horizon or (not fault and steps != limit)
            or writes.shape != (steps, 19) or z["rows"].shape != (steps+1, 59)
            or z["robust_targets"].shape != (steps, 50) or z["knee_z"].shape != (steps+1, 4)
            or len(z["robust_phase"]) != steps
            or not all(np.isfinite(z[key]).all() for key in ("rows","write","knee_z","robust_targets"))
            or not np.array_equal(z["rows"][:,0], np.arange(steps+1))
            or not np.array_equal(z["robust_targets"][:, 0], np.arange(steps))
            or not np.all(writes[:, 0] == 1.) or writes[:, 2:7].any()
            or not z["boot"] or len(z["attempts"]) or np.any(z["prep"])):
        raise ValueError("missing impact ticks or changed control")
    ground = ground_prefix(c, z, steps) if c.get("gen2_stage_four") else None
    if c.get("stratum") == "arm":
        arm_prefix(c, z, clock, steps)
    reports = _verify_prefix(c["gen2_impacts"], z, steps, horizon)
    if steps > clock.onset:
        report, = reports
        if (report["start"] != clock.onset or report["recovery_end"] != clock.deadline
                or report["release"] != min(steps, clock.deadline-50)):
            raise ValueError("impact timing mismatch")
    elif reports:
        raise ValueError("premature impact")
    truncated = not fault and steps < horizon
    values = reward(z["rows"], z["knee_z"], z["robust_targets"], fault=fault, horizon=horizon,
                    truncated=truncated, placement_phases=z["robust_phase"], rules=RANDOM,
                    window_credit=clock)
    if not np.isfinite(values).all():
        raise ValueError("nonfinite training reward")
    info = dict(steps=steps, fault=fault, truncated=truncated, ground=ground,
                force_ticks=max(0, min(steps, clock.deadline-50)-clock.onset),
                observed_recovery=steps >= clock.deadline, promote=False)
    if audit_overlap:
        if __package__:
            from .go2_gen2_impact_timing import training_overlap
        else:
            from go2_gen2_impact_timing import training_overlap
        info["delivery"] = training_overlap(z, c, clock, reports, ground)
    return values, info
