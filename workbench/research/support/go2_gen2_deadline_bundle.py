"""Freeze the authorised plant overlay and unsigned command schedules.

This step never loads or samples a hidden trial. The only fields inserted on
the server are the hash and location of each verified predecessor.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path

from . import go2_gen2_deadline_overlay as patch
from . import go2_gen2_deadline_training as spec
from ..experiments import go2_gen2_mixed_terrain as terrain

ROOT = Path(__file__).resolve().parents[1]
BASE = "bb21a1bc5a7d1140012d6aa478ce26baead7397596e395021f1d8db9a3d0ebbb"


def write(path, raw):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not isinstance(raw, bytes):
        raw = json.dumps(raw, sort_keys=True, allow_nan=False).encode()
    if path.exists():
        if path.is_symlink() or path.read_bytes() != raw:
            raise ValueError("conflicting registration " + str(path))
    else:
        with path.open("xb") as f:
            f.write(raw)
    return sha256(raw).hexdigest()


def assemble(parent, root=ROOT):
    name = "go2_compound_trial.py"
    raw = (parent/name).read_bytes()
    if sha256(raw).hexdigest() != BASE:
        raise ValueError("unexpected parent controller")
    modules = patch.overlay(parent, root)
    modules.update(spec.worker_files(root))
    # Sim launches go2_gen2_run by package name, then starts the physical
    # trial as a flat module. Bind both checks to the experiment's own
    # criteria, even when the installed support package predates surfaces.
    contract = "go2_gen2_deadline_contract.py"
    modules[contract] = worker_contract(modules[contract])
    modules[name] = patch.trial(terrain.overlay(raw.decode()).encode())
    analysis = root/"analysis"
    for key in ("go2_gen2_mixed_terrain.py", "go2_gen2_impact.py", "go2_gen2_wrench.py",
                "go2_robust_terrain.py", "go2_gen2_surface.py", "go2_gen2_replay.py"):
        modules[key] = (root/"experiments"/key).read_bytes()
    for key in ("go2_gen2_impact_readback.py", "go2_compound_score.py",
                "go2_robust_acceptance_registry.py", "go2_gen2_deadline_audit.py"):
        modules[key] = (analysis/key).read_bytes()
    modules["go2_gen2_impact_surface.py"] = (root/"support/go2_gen2_impact_surface.py").read_bytes()
    modules["go2_gen2_mixed_terrain_audit.py"] = (analysis/"go2_gen2_mixed_terrain.py").read_bytes()
    surface = (analysis/"go2_gen2_surface.py").read_text()
    if surface.count("from .") != 2:
        raise ValueError("changed material checker imports")
    modules["go2_gen2_surface_audit.py"] = surface.replace("from .", "from ").encode()
    for key, source in modules.items():
        compile(source, key, "exec")
    return modules


def worker_contract(raw):
    name = "from ..support.go2_gen2_criteria import criteria"
    return patch._replace(raw.decode(), name, "from .go2_gen2_criteria import criteria").encode()


def freeze(base, out, *, indices, mixed=True):
    source = base/"turn965control/workbench/research/experiments"
    evidence = base/"v2-input975-split"
    registry = json.loads((evidence/"splits.json").read_bytes())
    counts = spec.validate_splits(registry)
    avoid = [v for group in registry["public"].values() for v in group]
    record = dict(mixed=mixed, study_only=True, promote=False, inventory=counts, parents={},
                  controller=BASE, events={}, modules={})
    for name, raw in assemble(source).items():
        record["modules"][name] = write(out/"worker"/name, raw)
    record["splits"] = write(out/"splits.json", registry)
    reward = json.loads((base/"v2-input975/reward-v5.json").read_bytes())
    if not reward["ok"] or reward["promote"]:
        raise ValueError("failed counterfactuals")
    record["counterfactual"] = write(out/"reward-v5.json", reward)
    for seed in spec.SEEDS:
        tag = f"dr{seed}"
        v10 = base/f"jobs-brake780-{tag}/optimized/work/trials/results/{tag}-v10.npz"
        anchors = {tag: v10, f"nom{seed}": v10}
        record["parents"][tag] = spec.V10[seed]
        for u in indices:
            group = spec.UPDATES[u]
            cases = json.loads((evidence/f"{seed}-{group.name}.json").read_bytes())
            if mixed and u == 0:
                cases = spec.terrain_cases(cases)
            if mixed and u == 3:
                cases = spec.wrap_cases(cases)
            rows = spec.templates(seed, u, anchors, cases=cases, exposed=avoid)
            for label, batch in rows.items():
                key = f"{label}-u{u}.json"
                record["events"][key] = dict(pin=write(out/"plans"/key, batch),
                                             steps=group.budget, pairs=group.pairs,
                                             split=bool(mixed and label == tag and u in (0, 3)))
    return write(out/"bundle.json", record)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("base", type=Path)
    cli.add_argument("out", type=Path)
    cli.add_argument("--updates", type=int, choices=range(6), nargs="+", required=True)
    cli.add_argument("--flat", action="store_true")
    args = cli.parse_args()
    print(freeze(args.base, args.out, indices=args.updates, mixed=not args.flat))
