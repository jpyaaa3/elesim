"""Paired Gaussian policy gradients in one isolated single-plant GPU worker.

Same number of controlled physics steps in each branch. Failed episodes
terminate immediately. The next independent trajectory consumes the unused
budget. The last such trajectory may be time limited, never scored as a pass.
"""
from __future__ import annotations

from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

if __package__:
    from .go2_robust_actor import SHAPE, read, save
    from .go2_robust_reward import labels, reward
else:
    from go2_robust_actor import SHAPE, read, save
    from go2_robust_reward import labels, reward


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def _brake_channel(c):
    """Require the opt-in on both the physical plan and the actor input."""
    spec = c.get("robust", {})
    if "gen2_brake_only" not in c and "brake_only" not in spec:
        return None
    if __package__:
        from .go2_gen2_actor import BRAKE, brake_exploration
        from .go2_gen2_credit_clock import contract
    else:
        from go2_gen2_actor import BRAKE, brake_exploration
        from go2_gen2_credit_clock import contract
    if (c.get("gen2_brake_only") is not True or not brake_exploration(spec)
            or c.get("gen2_stage_two") is not True or c.get("stratum") != "load_arm"
            or c.get("credit_version") != 2):
        raise ValueError("Unregistered brake-only training")
    contract(c)
    return BRAKE


def _batch_channel(cases):
    channels = {_brake_channel(c) for c in cases}
    if len(channels) > 1:
        raise ValueError("Mixed brake-only and ordinary exploration")
    return next(iter(channels), None)


def episode(z, weights, critic, *, registered_impact=None):
    c = json.loads(str(z["case"]))
    if registered_impact is not None:
        if __package__:
            from ..analysis.go2_gen2_impact_reward import training_prefix
        else:
            from go2_gen2_impact_reward import training_prefix
        values, info = training_prefix(registered_impact, z)
        return _option_credit(c, z, weights, critic, values, info["fault"], info["truncated"])
    # A trace can survive a missing schedule, even if the trial ended before onset.
    if ("gen2_impacts" in c or "g2_impact_pose" in z or "g2_onset_poses" in z
            or (c.get("credit_version") == 4 and c.get("gen2_stage_four") is not True)):
        raise ValueError("unregistered impact in training record")
    fault = str(z["fault"])
    r, t = z["rows"], z["robust_targets"]
    if c.get("credit_version") == 4:
        if __package__:
            from ..analysis.go2_gen2_impact_reward import ground_prefix
        else:
            from go2_gen2_impact_reward import ground_prefix
        ground_prefix(c, z, len(t))
    h = c["n"] + c.get("tail", 220)
    truncated = not fault and len(t) < h
    if ((truncated and c.get("training_limit") != len(t))
            or (not z["boot"]) or len(z["attempts"]) or np.any(z["prep"])
            or np.any(z["write"][:, 0] != 1.) or np.any(z["write"][:, 2:7])
            or not np.array_equal(t[:, 0], np.arange(len(t)))
            or str(z["rl_checkpoint"]) != c["robust"]["sha256"]):
        raise ValueError("Wrong observation horizon, intervention, actor or solver")
    if "credit_version" in c:
        if __package__:
            from .go2_gen2_credit_clock import training_reward
        else:
            from go2_gen2_credit_clock import training_reward
        rt = training_reward(c,r,z["knee_z"],t,z["robust_phase"],fault,truncated)
    else:
        rt = reward(r, z["knee_z"], t, fault=fault, horizon=h, truncated=truncated,
                    placement_phases=z["robust_phase"] if c["robust"]["mode"] == "gen2" else None)
    return _option_credit(c, z, weights, critic, rt, fault, truncated)


def _option_credit(c, z, weights, critic, rt, fault, truncated):
    brake = _brake_channel(c)
    r, t = z["rows"], z["robust_targets"]
    o = z["rl_options"]
    if not len(o):
        if np.any(t[:, 2:26]):
            raise ValueError("Motor change without policy decision")
        return dict(reward=rt, empty=True)
    ch = o[:, 1].astype(int)
    f = o[:, 7:]
    sigma = c["robust"]["sigma"]
    mu = np.sum(weights[ch]*f, axis=1)
    predicted = np.sum(critic[ch]*f, axis=1)
    if not 0 < sigma <= 1. or not np.isfinite(o).all():
        raise ValueError("Exploration density missing")
    logp = -.5*((o[:, 2]-mu)/sigma)**2 - np.log(sigma*np.sqrt(2.*np.pi))
    scale = np.full(len(ch), sigma)
    if brake is not None:
        active = ch == brake
        if (np.any(o[:, 1] != ch) or np.any(o[~active, 2] != o[~active, 3])
                or np.any(o[~active, 4:6] != 0.)
                or np.any(z["robust_phase"][::2][z["rl_index"][:, brake] >= 0] != "decel")):
            raise ValueError("Invalid brake-only option trace")
        spec = c["robust"]
        draws = [np.random.default_rng([spec["noise"], brake, i]).normal()
                 for i in range(int(active.sum()))]
        np.testing.assert_allclose(o[active, 2], o[active, 3] + spec["sign"]*sigma*np.asarray(draws),
                                   atol=1.e-11, rtol=1.e-11)
        scale[~active] = logp[~active] = 0.
    np.testing.assert_allclose(o[:, 3:7], np.column_stack((mu, scale, logp, predicted)),
                               atol=1.e-11, rtol=1.e-11)
    # If a sampled option is interrupted by the budget, bootstrap its
    # unobserved continuation with the frozen option value.
    bootstrap = float(predicted[o[:,0] == o[-1,0]].mean()) if truncated else 0.
    data = labels(o, z["rl_index"], r, rt, fault=fault, truncated=truncated,
                  bootstrap=bootstrap)
    return dict(data, reward=rt, empty=False, options=o, bootstrap=bootstrap,
                residual_peak=abs(t[:, 14:26]).max(),
                limited=float(np.mean(abs(t[:, 2:14]-t[:, 14:26])>1.e-9)))


def _scene(c):
    # Training limits can differ when the budget ends between signed draws.
    return ({k: v for k, v in c.items() if k not in ("name", "robust", "training_limit")},
            {k: v for k, v in c["robust"].items() if k != "sign"})


def aligned_credit(batch):
    """Use the mate's return from the same physical tick for extra decisions.

    An extra stance change has no matching option, but both full rollouts
    still observe rewards from that tick to release and Stand. Subtracting
    the same frozen state value on both sides cancels it. Keep original
    credit if either horizon is incomplete, including falls.
    """
    timed = any(c.get("credit_version") in (3, 4) for c, _ in batch)
    if timed:
        if __package__:
            from .go2_gen2_tracking_credit import Tracking
        else:
            from go2_gen2_tracking_credit import Tracking
        if len({c.get("credit_version") for c, _ in batch}) != 1:
            raise ValueError("mixed tracking clocks")
        if any("gen2_impacts" in c for c, _ in batch):
            if not all(c["credit_version"] == 4 and "gen2_impacts" in c for c, _ in batch):
                raise ValueError("mixed impact clocks")
            if __package__:
                from .go2_gen2_impact_credit import ImpactCredit
            else:
                from go2_gen2_impact_credit import ImpactCredit
            clock = ImpactCredit.planned
        else:
            clock = Tracking.for_case
    elif not any(c.get("credit_mode") for c, _ in batch):
        return batch
    peers = {}
    for c, data in batch:
        spec = c["robust"]
        key = spec["noise"], spec["sign"]
        if (key in peers or key[1] not in (-1, 1) or spec["mode"] != "gen2"
                or c.get("credit_mode") != "same_tick" or c["split"] != "train"):
            raise ValueError("invalid same-tick training pair")
        peers[key] = c, data
    result = []
    for (noise, sign), (c, data) in peers.items():
        other, mate = peers.get((noise, -sign), (None, None))
        if timed and other is not None and _scene(c) != _scene(other):
            raise ValueError("mismatched tracking scene")
        if other is not None and any(c.get(k) != other.get(k) for k in
                ("n","tail","cmd","switch","branch","train_block","gen2_probe","key","credit_version","stratum","train_parent")):
            raise ValueError("mismatched scene for same-tick credit")
        if (mate is None or data["empty"] or mate["empty"] or
                any(len(d["reward"]) != c["n"] + c["tail"] or np.any(d["failure"])
                    or np.any(d["timeout"]) for d in (data, mate))):
            # A short mate has no comparable suffix. Use independent
            # advantages rather than mixing a fall with an earlier window.
            if timed and not data["empty"]:
                data = dict(data, independent=range(len(data["options"])))
            result.append((c, data))
            continue
        value = data["advantage"].copy()
        boundaries = clock(c).boundaries if timed else ()
        remaining = defaultdict(list)
        for tick, channel in mate["options"][::-1, :2]:
            remaining[int(channel)].append(int(tick))
        independent = set()
        suffix = np.cumsum(mate["reward"][::-1])[::-1]
        for i, option in enumerate(data["options"]):
            start, channel = int(option[0]), int(option[1])
            if remaining[channel]:
                peer = remaining[channel].pop()
                if not any(min(start, peer) < end <= max(start, peer) for end in boundaries):
                    continue
            # Same draw, different sides of a completed window. Compare at
            # this decision's tick only, and do not spread the result twice.
            value[i] = .5*(data["returns"][i] - suffix[start])
            independent.add(i)
        if timed:
            data = dict(data, independent=independent)
        result.append((c, dict(data, advantage=value)))
    return result


def gradient(batch, weights, critic, radius=.22):
    """One regularized natural gradient step, per-channel mean KL <= radius²/2.

    No advantage from a previous policy is reused. An antithetic control
    variate pairs the same command, physics and noise stream by option index.
    Registered gen2 runs also align unmatched decisions on full horizons.
    Decisions missing from a fallen mate retain finite-horizon credit.
    """
    brake = _batch_channel(c for c, _ in batch)
    samples, pairs = [], defaultdict(dict)
    for c, data in aligned_credit(batch):
        if data["empty"]:
            continue
        spec = c["robust"]
        occurrence = defaultdict(int)
        independent = data.get("independent", ())
        for i, (o, adv, target) in enumerate(zip(data["options"], data["advantage"], data["returns"])):
            ch = int(o[1])
            # All options remain in the causal timeline. Only the stochastic
            # channel can contribute samples to either parameter update.
            if brake is not None and ch != brake:
                continue
            key = (spec["noise"], ch, occurrence[ch])
            occurrence[ch] += 1
            if i not in independent:
                if spec["sign"] in pairs[key]:
                    raise ValueError("Duplicate rollout for the same stochastic action")
                pairs[key][spec["sign"]] = len(samples)
            samples.append((o, adv, target))
    if not samples:
        raise ValueError("No physical actor choices")
    o = np.stack([s[0] for s in samples])
    adv = np.array([s[1] for s in samples])
    ret = np.array([s[2] for s in samples])
    for ids in pairs.values():
        if len(ids) == 2:
            l, r = ids[1], ids[-1]
            spread = (adv[l]-adv[r])*.5
            adv[l], adv[r] = spread, -spread
    after, value = weights.copy(), critic.copy()
    stats = []
    for ch in range(SHAPE[0]):
        mask = o[:, 1] == ch
        if not mask.any():
            stats.append([0., 0., 0., 0.])
            continue
        x, y = o[mask, 7:], ret[mask]
        mean, std = o[mask, 3:5].T
        normal = (o[mask, 2]-mean)/std
        gram = x.T @ x + np.eye(weights.shape[1])*2.
        # The baseline is held fixed throughout the batch.
        value[ch] = .5*critic[ch] + .5*np.linalg.solve(gram, x.T @ y)
        a = adv[mask] / max(1., float(np.sqrt(np.mean(adv[mask]**2))))
        step = np.linalg.solve(gram, x.T @ (normal*a*std))
        shift = (x @ step)/std
        scale = max(1., np.sqrt(np.mean(shift**2))/radius, abs(shift).max()/(2.*radius))
        after[ch] += step / scale
        kl = .5*np.mean(((x @ after[ch]-mean)/std)**2)
        if kl > .5*radius**2 + 1.e-10:
            raise ValueError("Excess mean KL")
        stats.append([len(y), y.mean(), abs(adv[mask]).mean(), kl])
    return after, value, np.asarray(stats)


def _brake_response(positive, negative, release, channel):
    """Stop at the first training pair if the measured plant cannot see the action."""
    a, b = positive["rows"], negative["rows"]
    wa, wb = positive["write"], negative["write"]
    end = min(len(wa), len(wb), release + 24)
    if (end <= release or not np.array_equal(wa[:release], wb[:release])
            or not np.array_equal(a[:release+1], b[:release+1])):
        raise ValueError("Unmatched approach to the first brake")
    changed = np.flatnonzero(np.any(wa[:end, 7:] != wb[:end, 7:], axis=1))
    if not len(changed):
        raise ValueError("No signed brake action reached the motors")
    k = int(changed[0])
    if (not np.array_equal(a[:k+1], b[:k+1])
            or any(z["robust_phase"][k] != "decel" or z["rl_index"][k//2, channel] < 0
                   or z["write"][k, 1] != 0 for z in (positive, negative))
            or np.array_equal(a[k+1, 14:44], b[k+1, 14:44])
            or np.array_equal(a[k+1:end+1, 10:14], b[k+1:end+1, 10:14])):
        raise ValueError("Missing first brake motion or support response")
    return k


def train(plan, out, run, plan_hash):
    """Resume at an exact batch boundary, checking existing trajectories."""
    brake = _batch_channel(plan)
    blocks = defaultdict(list)
    for row in plan:
        blocks[row["train_block"]].append(row)
    if not plan or sorted(blocks) != list(range(len(blocks))):
        raise ValueError("Invalid update schedule")
    initial = plan[0]["robust"]
    loader, writer, credit, update = read, save, episode, gradient
    if any(row["robust"]["mode"] != initial["mode"] for row in plan):
        raise ValueError("Mixed training policies")
    if initial["mode"] == "context":
        if __package__:
            from . import go2_robust_context as context
        else:
            import go2_robust_context as context
        loader, writer, credit, update = context.load, context.save, context.credit, context.improve
    elif initial["mode"] == "binary":
        if __package__:
            from . import go2_robust_binary as binary
        else:
            import go2_robust_binary as binary
        loader, writer, credit, update = binary.load, binary.save, binary.credit, binary.improve
    elif initial["mode"] == "gen2":
        if __package__:
            from . import go2_gen2_actor as actor
        else:
            import go2_gen2_actor as actor
        loader, writer = actor.read, actor.save
    elif initial["mode"] != "actor":
        raise ValueError("Unknown training policy")
    path, checkpoint = Path(initial["path"]), initial["sha256"]
    w, v, updates = loader(path, checkpoint)
    tag = plan[0]["branch"]
    register = []
    for j, cases in blocks.items():
        budget = cases[0]["train_budget"]
        impacts = any("gen2_impacts" in c for c in cases)
        if not impacts and any(c.get("credit_version") == 4 for c in cases):
            if __package__:
                from .go2_gen2_credit_clock import contract
            else:
                from go2_gen2_credit_clock import contract
            for c in cases:
                if c.get("credit_version") != 4:
                    raise ValueError("mixed impact controls")
                contract(c)
        if impacts and (initial["mode"] != "gen2" or not all(
                c.get("credit_version") == 4 and "gen2_impacts" in c for c in cases)):
            raise ValueError("mixed or unregistered impact update")
        batch = []
        consumed = 0
        records = []
        for source in cases:
            if source["branch"] != tag or source["split"] != "train" or source["train_budget"] != budget:
                raise ValueError("Mixed updates")
            if consumed == budget:
                break
            limit = min(budget-consumed, source["n"]+source.get("tail", 220))
            case = dict(source, boot=True, training_limit=limit, robust=dict(
                source["robust"], path=str(path), sha256=checkpoint))
            p = out/(case["name"]+".npz")
            if not p.exists():
                run(case)
            with np.load(p, allow_pickle=False) as z:
                if json.loads(str(z["case"])) != case or str(z["plan_hash"]) != plan_hash:
                    raise ValueError("Stale trajectory")
                data = credit(z, w, v, registered_impact=case) if impacts else credit(z, w, v)
                spent = len(data["reward"])
                if not 0 < spent <= limit:
                    raise ValueError("Invalid sample count")
                consumed += spent
                records.append(dict(name=case["name"], sha256=digest(p), steps=spent,
                                    options=len(z["rl_options"]), fault=str(z["fault"]),
                                    budget_cut=bool(not str(z["fault"]) and spent < case["n"]+case.get("tail", 220)),
                                    reward=float(data["reward"].sum())))
            batch.append((case, data))
            np.savez_compressed(out/(case["name"]+".credit.npz"), **data)
            if brake is not None and len(batch) == 2:
                first = batch[0][0]
                if (_scene(first) != _scene(case) or first["robust"]["sign"] != 1
                        or case["robust"]["sign"] != -1):
                    raise ValueError("Unmatched first brake pair")
                with np.load(out/(first["name"]+".npz"), allow_pickle=False) as pos, \
                        np.load(p, allow_pickle=False) as neg:
                    tick = _brake_response(pos, neg, case["n"], brake)
                print("FIRST_BRAKE", tag, case["n"], tick, flush=True)
        if consumed != budget:
            raise RuntimeError("Training reserve exhausted")
        w, v, stats = update(batch, w, v)
        updates += 1
        path = out/f"{tag}-v{updates}.npz"
        if path.exists():
            old_w, old_v, old_updates = loader(path, digest(path))
            if old_updates != updates or not np.array_equal(old_w, w) or not np.array_equal(old_v, v):
                raise ValueError("Mismatched restart")
            new_hash = digest(path)
        else:
            new_hash = writer(path, w, v, updates)
        register.append(dict(batch=j, from_sha256=checkpoint, to_sha256=new_hash, plan_hash=plan_hash,
                             trajectories=records, statistics=stats.tolist(), steps=consumed))
        if initial["mode"] == "context":
            register[-1]["coverage"] = context.coverage(cases, batch, stats)
        checkpoint = new_hash
        temp = out/f"{tag}.tmp"
        temp.write_text(json.dumps(register, indent=2, sort_keys=True, allow_nan=False))
        temp.replace(out/f"{tag}.json")
        print("UPDATE", tag, updates, consumed, stats.tolist(), checkpoint, flush=True)
