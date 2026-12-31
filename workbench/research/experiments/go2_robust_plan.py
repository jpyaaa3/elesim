"""Precommit command-matched nominal/randomized policy-gradient budgets."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .go2_compound_domains import certify_arm
from .go2_repair_evaluation import controller
from .go2_robust_actor import save, SHAPE

SEEDS = (1216201, 1216202)
DIRECTIONS = ("WQ", "DE", "SE", "AQ", "DQ", "WE", "AE", "SQ")


def start(path):
    path = Path(path)
    if not path.exists():
        save(path, np.zeros(SHAPE), np.zeros(SHAPE))
    from .go2_robust_train import digest
    return digest(path)


def sample(rng, key, n, level, randomized, index):
    # Do not let the command or its duration encode the selected perturbation.
    c = dict(key=key, n=n, group="train", split="train", domain="train",
             pose="home", gain=1., delay=0, gyro_sigma=0., push=0., mu=1.,
             dynamic=False, seed=int(rng.integers(10**8)), noise_seed=int(rng.integers(10**8)))
    fields = ("mu","gain","delay","gyro_sigma","capture","dynamic","push")
    if randomized:
        if level == 0:
            use = (rng.choice(fields),)
        else:
            use = rng.choice(fields, size=4, replace=False)
        if "mu" in use:
            c["mu"] = rng.uniform(.93, 1.07)
        if "gain" in use:
            c["gain"] = rng.uniform(.95, 1.025)
        if "delay" in use:
            c["delay"] = int(rng.integers(1, 3))
        if "gyro_sigma" in use:
            c["gyro_sigma"] = rng.uniform(.004, .012)
        if "push" in use:
            # Acceleration over 0.10 s, for the nominal full-body mass.
            c["push"] = rng.uniform(.50, .90)/1.9803112030029297
        if "capture" in use or "dynamic" in use:
            c["dynamic"] = "dynamic" in use
            c["pose"] = "home" if c["dynamic"] else "capture"
            c["arm_certificate"] = certify_arm()
    return dict(controller(c, "D2"), film=False)


def batches(seed, randomized, sha, *, begin=0, count=2, sigma=.16):
    """Equal n and control time. Use independent environment and action streams."""
    branch = ("dr-" if randomized else "nominal-")+str(seed)
    result = []
    for j in range(count):
        block = begin+j
        order = np.random.default_rng([seed, block//2, 460]).permutation(DIRECTIONS)
        base = list(order[4*(block%2):4*(block%2)+4])
        commands = base+list(order)
        n = 350+2*int(np.random.default_rng([seed, block, 477]).integers(24))
        for i, key in enumerate(commands):
            noise = 1000*seed + 16*block+i
            rng = np.random.default_rng([seed, block, i, 861])
            c = sample(rng, str(key), n, block, randomized, i)
            for sign in ((1, -1) if (block+i)%2 else (-1, 1)):
                spec = dict(mode="actor", path="/trial/plans/initial.npz",
                            sha256=sha, sign=sign, noise=noise, sigma=sigma)
                result.append(dict(c, robust=spec, branch=branch, train_block=j, train_budget=8*(n+220),
                                   name=f"{branch}-b{block}-p{i}-s{int(sign>0)}"))
    return result


def register(folder, seed, randomized):
    sha = start(folder/"plans/initial.npz")
    rows = batches(seed, randomized, sha)
    (folder/"plans"/(folder.name+".json")).write_text(
        json.dumps(rows, indent=1, sort_keys=True, allow_nan=False))
    return [x["train_budget"] for x in rows[::24]]


def discrete(root, seed, randomized, initial):
    """One binary intervention per matched pair, on exposed development states.

    All environment parameters stay outside the policy. Block two measures
    a brake or placement against the rollout with the already learned walk.
    """
    source = json.loads((root/"jg05/plans/jg05.json").read_text())
    anchors = [c for c in source if c["robust"]["mode"]=="zero"]
    if len(anchors)!=6 or seed not in SEEDS:
        raise ValueError("Missing exposed development anchors")
    role = ("dr-" if randomized else "nominal-")+str(seed)
    pairs = [[(0,0),(0,2),(0,3),(1,4),(1,5)],
             [(6,0),(6,3),(6,2),(4,1),(3,5)]]
    out = []
    for j, entries in enumerate(pairs):
        budget = sum(2*(anchors[a]["n"]+220) for _,a in entries)
        rng = np.random.default_rng([seed, j, 841])
        order = rng.permutation(len(entries))
        for i, ix in enumerate(list(order)*3):
            ch, anchor = entries[ix]
            c = dict(anchors[anchor])
            c.pop("parent")
            c.update(split="train", branch=role, film=False, train_block=j, train_budget=budget)
            # Repeat each failure in one block with its original noise, then
            # independently redraw the sensor stream. Release times never move.
            if (i+SEEDS.index(seed))%2 or i>=len(entries):
                c["noise_seed"] = int(rng.integers(1,10**8))
            if not randomized:
                # The experimental two-tick estimator and its associated
                # settle path cannot operate on synchronous nominal samples.
                for field in ("arm_certificate", "arm_diagnostics", "release_arm_servo",
                              "observation_lead", "timed_settle", "floor_return"):
                    c.pop(field, None)
                c.update(pose="home", dynamic=False, domain="train", mu=1., gain=1.,
                         push=0., delay=0, gyro_sigma=0.)
            token = int(rng.integers(1,2**31))
            for sign in (1,-1):
                spec = dict(mode="binary", path="/trial/plans/initial.npz", sha256=initial,
                            noise=token, explore=ch, sign=sign)
                out.append(dict(c,robust=spec,name=f"{role}-b{j}-p{i}-s{int(sign>0)}"))
    return out


def register_discrete(folder, seed, randomized):
    from .go2_robust_binary import save as store
    initial = store(folder/"plans/initial.npz",np.zeros(SHAPE),np.zeros(SHAPE))
    plan = discrete(folder.parent,seed,randomized,initial)
    (folder/"plans"/(folder.name+".json")).write_text(
        json.dumps(plan, indent=1, sort_keys=True, allow_nan=False))
    return [x["train_budget"] for x in plan[::30]]


def register_context(folder, seed, randomized):
    from . import go2_robust_context as context
    from .go2_robust_context_plan import contextual

    initial = context.save(folder/"plans/initial.npz", np.zeros(context.SHAPE), np.zeros(context.SHAPE))
    plan = contextual(folder.parent, seed, randomized, initial)
    with (folder/"plans"/(folder.name+".json")).open("x") as stream:
        json.dump(plan, stream, indent=1, sort_keys=True, allow_nan=False)
    return list({row["train_block"]: row["train_budget"] for row in plan}.values())
