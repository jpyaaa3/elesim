"""Assemble the *public* list for a future freeze. No access to unused draws."""
from __future__ import annotations

from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path

import numpy as np

from ..analysis import go2_robust_acceptance_registry as reg
from . import go2_robust_integration as integration
from .go2_robust_inventory import regression_cases
from .go2_robust_plan import DIRECTIONS, SEEDS
from .go2_robust_reserve_cases import arm_certificate, coarse_signature


def selection(seed, roles, forbidden):
    """Two independent arm/impulse/latency settings per motion command."""
    cert = arm_certificate()
    seen = set(forbidden)
    checks = []
    for i, key in enumerate(DIRECTIONS):
        for j in range(2):
            rng = np.random.default_rng([seed, i, j])
            name = f"select-{seed}-{key}-{j}"
            c = dict(name=name, group="X", key=key, split="select", pose="home" if j else "capture",
                     n=int(rng.integers(350,398)), noise_seed=int(rng.integers(10**8)),
                     seed=int(rng.integers(10**8)), dynamic=bool(j), arm_certificate=cert,
                     domain="X2" if j else "X1", delay=int(rng.integers(1,3)),
                     gyro_sigma=rng.uniform(.004,.012), push=rng.uniform(.50,.90)/1.9803112030029297,
                     gain=rng.uniform(.95,1.025), mu=rng.uniform(.93,1.07))
            if j:
                c.update(arm_diagnostics=True,release_arm_servo=True)
            start = len(checks)%len(roles)
            c["order"] = roles[start:]+roles[:start]
            identity = coarse_signature(c)
            reg.require(identity not in seen, "selection overlaps prior data")
            seen.add(identity)
            checks.append(dict(id=name, group="X", key=key, split="select",
                               condition=c, roles=roles))
    return checks


def public(root, prior, seed):
    plan = dict(seeds=list(SEEDS), teacher=False, reserve="reserve", cases=regression_cases(prior),
                handover_faults=integration.handover_faults(), selection=seed)
    plan["cases"].extend(integration.cases(prior))
    old = reg.read(root/"reserve/history.json")["signatures"]
    forbidden = set(old) | {coarse_signature(c["condition"]) for c in plan["cases"]}
    for f in sorted(root.glob("*/plans/*.json")):
        rows = reg.read(f)
        if isinstance(rows, list):
            forbidden.update(coarse_signature(c) for c in rows if isinstance(c,dict)
                             and c.get("key") in DIRECTIONS and c.get("split")=="train")
    plan["cases"].extend(selection(seed, ["off", *reg.branches(plan)], forbidden))
    reg.require(len({c["id"] for c in plan["cases"]})==len(plan["cases"]), "duplicate public id")
    for group, expected in reg.GROUPS.items():
        if group not in reg.E:
            actual = Counter(c["group"] for c in plan["cases"] if c["split"]==group)
            reg.require(actual==expected, f"unregistered {group} population")
    return plan


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("prior", type=Path)
    parser.add_argument("--selection", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    plan = public(args.root, args.prior, args.selection)
    content = json.dumps(plan, sort_keys=True, indent=1, allow_nan=False)
    if args.out.exists():
        reg.require(args.out.read_text() == content, "cannot replace an existing registration")
    else:
        with args.out.open("x") as f:
            f.write(content)
    print(reg.fingerprint(args.out), len(plan["cases"]), sum(len(c["roles"]) for c in plan["cases"]))


if __name__ == "__main__":
    main()
