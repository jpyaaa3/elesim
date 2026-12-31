"""Isolated entry for the 1206 public MPPI diagnostic. Never import this in D2."""
from argparse import ArgumentParser
from hashlib import sha256
import json
import os
from pathlib import Path
import sys


def check(row, manifest, seed, model, scratch):
    """No GPU or solver. Resolve the exact flat imports and loaded model."""
    from types import SimpleNamespace
    import go2_gen2_teacher_trial as trial
    from go2_gen2_teacher_plant import adopt, build, reset
    from go2_gen2_teacher_audit import TeacherAudit
    from go2_gen2_surface import surface
    from go2_gen2_stance_load import StanceLoad
    from go2_gen2_walk_support import MovingSupport
    from go2_compound_domains import Domain
    from go2_compound_trial import Audit

    if not all(callable(x) for x in (adopt, build, reset, TeacherAudit, StanceLoad, MovingSupport,
                                     Domain, Audit)):
        raise ValueError("missing isolated trial dependency")
    if any(x in sys.modules for x in ("genesis", "quadrants")):
        raise RuntimeError("physics loaded before engine pin")
    t = trial.materialize(row, manifest, seed)
    if surface(row)[2].tolist() != [.8, .8]:
        raise ValueError("unexpected surface")
    ab = SimpleNamespace(MODEL=model, URDF_HASH="a1b5b53574e06034dc9086625b021114a4e16df46218bffd98de5b5198d5b157")
    with trial.assembly(ab, t, scratch):
        return dict(seed=seed, name=t.case["name"], scene=t.case["scene"],
                    case=trial.digest(t.case), model=ab.URDF_HASH,
                    command=t.record["command_sha256"], arm=t.record["arm_sha256"])


def capture(plan, model, config, engine, output):
    """Exactly one clean physics process. The enclosing bench owns admission and timeout."""
    import numpy as np
    from go2_gen2_engine import activate
    from go2_gen2_teacher_trial import diagnostic

    if set(plan) != {"row", "manifest", "seed", "check"}:
        raise ValueError("one registered MPPI case required")
    row, manifest, seed = plan["row"], plan["manifest"], plan["seed"]
    verified = check(row, manifest, seed, model, output)
    if verified != plan["check"]:
        raise ValueError("different MPPI diagnostic clock")
    target = output/"results"
    target.mkdir(exist_ok=False)
    os.environ.update(GO2_TRIAL_MODEL_DIR=str(model), GO2_TRIAL_SIM_CONFIG=str(config),
                      XLA_PYTHON_CLIENT_PREALLOCATE="false")
    with activate(engine, output):
        import go2_flat_ab as ab
        evidence = diagnostic(ab, row, manifest, seed, output)
        result = target/(verified["name"]+".npz")
        partial = result.with_suffix(".partial")
        with partial.open("xb") as handle:
            np.savez_compressed(handle, **evidence)
        partial.rename(result)
        hashes = {result.name: sha256(result.read_bytes()).hexdigest()}
    receipt = dict(accepted=True, files=hashes, scope="collection only, no motion verdict",
                   input=verified, train=False, promote=False)
    with (output/"receipt.json").open("x") as out:
        json.dump(receipt, out, allow_nan=False, sort_keys=True)


def main():
    parser = ArgumentParser(description=__doc__)
    for key in ("source", "model", "plan", "output"):
        parser.add_argument("--"+key, type=Path, required=True)
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--engine", type=Path)
    args = parser.parse_args()
    if Path(__file__).resolve().parent != args.source.resolve():
        raise ValueError("different research root")
    sys.path.insert(0, str(args.source))
    plan = json.loads(args.plan.read_bytes())
    if args.check_only:
        if (args.config or args.engine or set(plan) != {"rows", "manifest", "seed"}
                or len(plan["rows"]) != 8):
            raise ValueError("an input-only dry run needs all eight clocks")
        records = [check(r, plan["manifest"], plan["seed"], args.model, args.output)
                   for r in plan["rows"]]
        if len({r["scene"] for r in records}) != 8:
            raise ValueError("duplicate trial")
        print(json.dumps(records, allow_nan=False, sort_keys=True))
    elif args.config and args.engine:
        capture(plan, args.model, args.config, args.engine, args.output)
    else:
        parser.error("a physical capture requires the bench config and engine")


if __name__ == "__main__":
    main()
