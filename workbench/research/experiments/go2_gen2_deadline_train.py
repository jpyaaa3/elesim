"""Selective steering and translation credit, version 5, simulation only.

An option remains in the full causal trace even if its row is frozen. Only
after density, clock, readback and horizon checks do we select the trainable
options for the inherited regularized update.
"""
from collections import defaultdict
from functools import partial
import json

import numpy as np

if __package__:
    from . import go2_gen2_deadline as policy, go2_robust_train as base
    from .go2_gen2_deadline_contract import contract, validate_batch
    from .go2_gen2_tracking_credit import Tracking
    from .go2_robust_reward import intervals, labels, reward, speeds
else:
    import go2_gen2_deadline as policy
    import go2_robust_train as base
    from go2_gen2_deadline_contract import contract, validate_batch
    from go2_gen2_tracking_credit import Tracking
    from go2_robust_reward import intervals, labels, reward, speeds


def register(plan):
    validate_batch(plan)
    ref = policy.anchor(plan[0]["robust"])
    return partial(policy.read, frozen=ref), partial(policy.save, frozen=ref), episode, gradient


def reversal_reward(rows):
    """Use the transition that followed each command, never its entering speed."""
    motion = speeds(rows)
    u = rows[:-1, 56:59]
    extra = np.zeros(len(u))
    for start, end in intervals(u):
        if not start:
            continue
        axes = u[start-1] * u[start] < 0.
        if axes.any():
            stop = min(start+30, end)
            ratio = motion[start:stop, axes]/u[start, axes]
            cost = .04*np.clip(-ratio, 0., 1.) + .02*np.clip(abs(1.-ratio), 0., 1.)
            extra[start:stop] = -cost.mean(axis=1)
    return extra


def training_reward(c, rows, knee, targets, phases, fault, truncated):
    """Reuse the same measured windows and preserve the flat 220 + 80 guard."""
    rules = contract(c)
    horizon, scored = c["n"]+c["tail"], c["n"]+rules.tail
    steps = len(targets)
    if (not 0 < steps <= horizon or rows.shape != (steps+1, 59)
            or phases.shape != (steps,) or knee.shape != (steps+1, 4)
            or targets.shape != (steps, 50) or truncated != (not fault and steps < horizon)
            or not np.array_equal(rows[:, 0], np.arange(steps+1))
            or not all(np.isfinite(a).all() for a in (rows, knee, targets))):
        raise ValueError("invalid deadline physical horizon")
    length = min(steps, scored)
    clock = Tracking.for_case(c)
    clock.verify(rows)
    rt = reward(rows[:length+1], knee[:length+1], targets[:length], horizon=scored,
                fault=bool(fault and steps <= scored), truncated=bool(truncated and steps < scored),
                placement_phases=phases[:length], rules=rules, window_credit=clock)
    rt += reversal_reward(rows[:length+1])
    if steps <= scored:
        if fault:
            rt[-1] -= .06*(horizon-scored)
        return rt
    extra = rows[scored+1:]
    guard = np.zeros(steps-scored)
    invalid = ((extra[:, 9] != 1) | np.any(extra[:, 7:9], axis=1)
               | (abs(extra[:, 4:6]).max(1) > rules.tilt))
    if invalid.any():
        guard[np.argmax(invalid)] -= 18.
    if fault:
        guard[-1] -= 35. + .06*(horizon-steps)
    return np.r_[rt, guard]


def _readback(c, z, rows):
    steps = len(rows)-1
    mu = np.asarray(z["mu"])
    if mu.shape != (4,) or not np.allclose(mu, .8, atol=1.e-6, rtol=0.):
        raise ValueError("changed initial material")
    if "gen2_surface" in c:
        s = c["gen2_surface"]
        feet = rows[:-1, 44:56].reshape(-1, 4, 3)
        after = feet[:, :, :2] @ s["normal"] >= s["offset_m"]
        material, reaction = z["gen2_material"], z["gen2_reaction"]
        if (material.shape != (steps, 4) or reaction.shape != (steps, 4, 3)
                or not np.isfinite(reaction).all() or (reaction[:, :, 2] < 0.).any()
                or not np.allclose(material, np.where(after, s["after"], s["before"]),
                                   atol=1.e-7, rtol=1.e-6)
                or not np.allclose(reaction[:, :, 2], rows[1:, 10:14], atol=1.e-4, rtol=1.e-5)):
            raise ValueError("different applied floor or reaction")
    elif "gen2_material" in z or "gen2_reaction" in z:
        raise ValueError("unexpected material variation")
    if "gen2_carry" in c:
        if __package__:
            from .go2_gen2_deadline_training_worker import verify_arm_prefix
        else:
            from go2_gen2_deadline_training_worker import verify_arm_prefix
        verify_arm_prefix(c, z, steps)
    if "gen2_impacts" in c or "gen2_terrain" in c:
        if __package__:
            from ..analysis import go2_gen2_mixed_terrain as mixed
        else:
            import go2_gen2_mixed_terrain_audit as mixed
        report = mixed.impact(z, c) if "gen2_impacts" in c else mixed.audit(z, c)
        if not report["ok"]:
            raise ValueError(f"invalid mixed physics: {report['errors']}")
    elif "g2_impact_pose" in z or "g2_onset_poses" in z:
        raise ValueError("unregistered impact trace")


def _density(o, early, weights, critic, spec):
    if (o.ndim != 2 or o.shape[1] != weights.shape[1]+7 or not np.isfinite(o).all()
            or early.shape != (len(o),) or early.dtype != np.bool_):
        raise ValueError("invalid option evidence")
    ch = o[:, 1].astype(int)
    if (not np.array_equal(o[:, :2], o[:, :2].astype(int))
            or (ch < 0).any() or (ch >= len(weights)).any()
            or (ch[early] != policy.TRANSLATE).any()):
        raise ValueError("unknown deadline action")
    active = np.isin(ch, policy.ACTIVE)
    if (np.any(o[~active, 2] != o[~active, 3]) or o[~active, 4:6].any()
            or spec["sigma"] != .12 or spec["sign"] not in (-1, 1)):
        raise ValueError("frozen action or wrong variance")
    features = o[:, 7:]
    mu = np.sum(weights[ch] * features, axis=1)
    value = np.sum(critic[ch] * features, axis=1)
    raw, sigma, logp = mu.copy(), np.zeros(len(ch)), np.zeros(len(ch))
    count = defaultdict(int)
    for i in np.flatnonzero(active):
        key = int(ch[i]), bool(early[i])
        eps = policy.draw(spec["noise"], key[0], count[key], early=key[1])
        count[key] += 1
        raw[i] += spec["sign"]*.12*eps
        sigma[i] = .12
        logp[i] = -.5*eps**2 - np.log(.12*np.sqrt(2.*np.pi))
    np.testing.assert_allclose(o[:, 2:7], np.column_stack((raw, mu, sigma, logp, value)),
                               atol=1.e-11, rtol=1.e-11)
    return value


def _early_window(z, early, index):
    """Replay eligibility on delivered feedback, including odd-tick crossings."""
    phases, feedback = z["robust_phase"], z["robust_feedback"]
    if feedback.shape != (len(phases), 52) or not np.isfinite(feedback).all():
        raise ValueError("missing delivered measurements")
    cmd = feedback[:, :3]
    yaw = feedback[:, 5]
    x, y = feedback[:, 6:8].T
    velocity = np.column_stack((x*np.cos(yaw)+y*np.sin(yaw), y*np.cos(yaw)-x*np.sin(yaw)))
    allowed = np.zeros(len(cmd), dtype=bool)
    for k, end in intervals(cmd):
        if not k or phases[k-1] != "walk":
            continue
        end = min(k+10, end)
        reversed_axes = cmd[k-1, :2]*cmd[k, :2] < 0.
        opposing = velocity[k:end]*cmd[k, :2] < 0.
        opposing &= (phases[k:end] == "walk")[:, None]
        loaded = (feedback[k:end, 12:16] > 7.).sum(1) >= 2
        allowed[k:end] = loaded & np.any(reversed_axes & np.logical_and.accumulate(opposing), axis=1)
    found = np.isin(index[:, policy.TRANSLATE], np.flatnonzero(early))
    if np.any(found & ~allowed[::2]):
        raise ValueError("early action outside loaded reversal")


def episode(z, weights, critic, *, registered_impact=None):
    c = json.loads(str(z["case"]))
    contract(c)
    if registered_impact is not None and c != registered_impact:
        raise ValueError("changed registered practice")
    spec, fault = c["robust"], str(z["fault"])
    r, t, w = z["rows"], z["robust_targets"], z["write"]
    steps = len(t)
    limit = c["training_limit"]
    truncated = not fault and steps < c["n"]+c["tail"]
    policy.parent.check(weights, critic, c["train_parent"]["updates"])
    if (not 0 < steps <= limit or (not fault and steps != limit)
            or w.shape != (steps, 19) or not np.isfinite(w).all()
            or not z["boot"] or len(z["attempts"]) or np.any(z["prep"])
            or np.any(w[:, 0] != 1.) or np.any(w[:, 2:7])
            or not np.array_equal(t[:, 0], np.arange(steps))
            or str(z["rl_checkpoint"]) != spec["sha256"]
            or z["rl_updates"] != c["train_parent"]["updates"]
            or not np.array_equal(z["rl_anchor"], spec["anchor"])):
        raise ValueError("wrong physical tick, checkpoint or solver")
    _readback(c, z, r)
    knee = z["knee_z"]
    if "gen2_terrain" in c:
        # A foot may stand on a different ridge than the knee above it.
        knee = knee - z["terrain_knee_ground"]
    rt = training_reward(c, r, knee, t, z["robust_phase"], fault, truncated)
    o, early, index = z["rl_options"], z["rl_early"], z["rl_index"]
    predicted = _density(o, early, weights, critic, spec)
    if index.shape != ((steps+1)//2, len(weights)) or index.dtype.kind != "i":
        raise ValueError("missing option timeline")
    if not len(o):
        if t[:, 2:26].any() or np.any(index != -1):
            raise ValueError("motor change without policy decision")
        return dict(reward=rt, empty=True)
    _early_window(z, early, index)
    bootstrap = float(predicted[o[:, 0] == o[-1, 0]].mean()) if truncated else 0.
    data = labels(o, index, r, rt, fault=fault, truncated=truncated, bootstrap=bootstrap)
    return dict(data, reward=rt, empty=False, options=o, early=early, bootstrap=bootstrap,
                residual_peak=abs(t[:, 14:26]).max(),
                limited=float(np.mean(abs(t[:, 2:14]-t[:, 14:26]) > 1.e-9)))


def _selected(batch, weights, critic):
    """Pair only identical stream, occurrence and physical decision time."""
    selected, peers, scenes = [], {}, {}
    for c, data in batch:
        contract(c)
        spec = c["robust"]
        noise, sign = spec["noise"], spec["sign"]
        if (noise, sign) in scenes or scenes.get((noise, -sign), base._scene(c)) != base._scene(c):
            raise ValueError("duplicate sign or changed physical pair")
        scenes[noise, sign] = base._scene(c)
        if data["empty"]:
            continue
        options, early = data["options"], data["early"]
        _density(options, early, weights, critic, spec)
        take = np.isin(options[:, 1], policy.ACTIVE)
        o = options[take]
        adv = data["advantage"][take]
        ret = data["returns"][take]
        # Pairing is already complete here. Never allow the inherited
        # ordinal-only fallback to bind a different physical decision.
        selected.append((dict(robust=spec), dict(empty=not len(o), options=o,
                         advantage=adv, returns=ret, independent=range(len(o)))))
        if (len(data["reward"]) < c["n"]+c["tail"] or np.any(data["failure"])
                or np.any(data["timeout"])):
            continue
        count = defaultdict(int)
        for i, (opt, quick) in enumerate(zip(o, early[take])):
            stream = int(opt[1]), bool(quick)
            key = noise, stream, count[stream], int(opt[0])
            count[stream] += 1
            if key in peers:
                mate, j = peers[key]
                spread = .5*(adv[i]-mate[j])
                adv[i], mate[j] = spread, -spread
            else:
                peers[key] = adv, i
    return selected


def gradient(batch, weights, critic, radius=.22):
    if radius != .22:
        raise ValueError("unregistered trust radius")
    selected = _selected(batch, weights, critic)
    actor, value, stats = base.gradient(selected, weights, critic, radius)
    frozen = list(policy.FROZEN)
    if (actor[frozen].tobytes() != weights[frozen].tobytes()
            or value[frozen].tobytes() != critic[frozen].tobytes() or stats[frozen].any()
            or not all(np.isfinite(x).all() for x in (actor, value, stats))):
        raise ValueError("invalid masked update")
    return actor, value, stats
