"""Run one pre-registered simulation-only research scenario set in the installed Sim bench."""
from pathlib import Path
from hashlib import sha256
import argparse
import json
import os
import runpy
import sys


def initialize(trials, output, parent=None):
    import numpy as np
    if __package__:
        from .go2_gen2_actor import SHAPE, save, read
    else:
        from go2_gen2_actor import SHAPE, save, read
    initial = trials[0].get("train_parent")
    if any(c.get("credit_version") == 4 or "gen2_stage_four" in c or "gen2_impacts" in c
           for c in trials):
        if __package__:
            from .go2_gen2_credit_clock import verify_impact_update
        else:
            from go2_gen2_credit_clock import verify_impact_update
        verify_impact_update(trials)
    if any(c.get("train_parent") != initial or c["branch"] != trials[0]["branch"]
           or c["robust"]["mode"] != "gen2" for c in trials):
        raise ValueError("mixed training parent")
    if initial is None:
        if parent is not None:
            raise ValueError("unregistered parent")
        path = output/"zero.npz"
        checkpoint = save(path, np.zeros(SHAPE), np.zeros(SHAPE))
        version = 0
    else:
        if (parent is None or initial["branch"] != trials[0]["branch"]
                or set(initial) != {"branch","sha256","updates"}):
            raise ValueError("wrong parent branch")
        checkpoint = initial["sha256"]
        _, _, version = read(parent, checkpoint)
        if version <= 0 or version != initial["updates"]:
            raise ValueError("wrong parent version")
        path = output/"parent.npz"
        with path.open("xb") as f:
            f.write(parent.read_bytes())
        read(path, checkpoint)
    for c in trials:
        c["robust"].update(path=str(path), sha256=checkpoint)
    return version, checkpoint


def main():
    parser = argparse.ArgumentParser()
    for key in ("config", "model", "source", "plan", "output"):
        parser.add_argument("--"+key, type=Path, required=True)
    parser.add_argument("--engine", type=Path)
    parser.add_argument("--parent", type=Path)
    args = parser.parse_args()
    os.environ["GO2_TRIAL_MODEL_DIR"] = str(args.model)
    os.environ["GO2_TRIAL_SIM_CONFIG"] = str(args.config)
    os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
    sys.path.insert(0,str(args.source))
    if args.engine:
        from go2_gen2_engine import activate
        engine = activate(args.engine, args.output)
    trials=json.loads(args.plan.read_text())
    names = [x["name"]+".npz" for x in trials]
    if not names or len(set(names))!=len(names) or any(Path(n).name!=n for n in names):
        raise ValueError("unregistered or duplicated case")
    out = args.output/"results"
    training = all("train_block" in c for c in trials)
    if args.parent is not None and not training:
        raise ValueError("training parent outside training")
    if training:
        start, checkpoint = initialize(trials,args.output,args.parent)
        args.plan = args.output/"effective.json"
        args.plan.write_text(json.dumps(trials, sort_keys=True))
    if any("gen2_carry" in c for c in trials):
        import go2_flat_ab as ab
        from go2_gen2_carry import assembly
        with assembly(ab, trials, args.output):
            sys.argv=["go2_compound_trial","--boot","--plan",str(args.plan),"--out",str(out)]
            runpy.run_module("go2_compound_trial",run_name="__main__")
    elif len(trials) == 1 and trials[0].get("gen2_static"):
        from go2_gen2_static import run
        from elesim_sim.config.loader import load_app_config
        run(trials[0],out,load_app_config(args.config,mode="remote"))
    elif all("gen2_stream" in c for c in trials):
        from go2_gen2_stream import run
        from elesim_sim.config.loader import load_app_config
        run(trials,out,load_app_config(args.config,mode="remote"))
    else:
        sys.argv=["go2_compound_trial","--boot","--plan",str(args.plan),"--out",str(out)]
        runpy.run_module("go2_compound_trial",run_name="__main__")
    if args.engine:
        engine.cleanup()
    if training:
        branch = trials[0]["branch"]
        ledger = json.loads((out/(branch+".json")).read_text())
        allowed = set(names)
        names = []
        for i, batch in enumerate(ledger, start+1):
            files = [r["name"]+".npz" for r in batch["trajectories"]]
            if not set(files) <= allowed or batch["from_sha256"] != checkpoint:
                raise ValueError("Unregistered training trajectory or parent")
            checkpoint = batch["to_sha256"]
            weights = f"{branch}-v{i}.npz"
            if sha256((out/weights).read_bytes()).hexdigest() != checkpoint:
                raise ValueError("Missing trained checkpoint")
            names.extend(files + [f[:-4]+".credit.npz" for f in files] + [weights])
    if sorted(p.name for p in out.glob("*.npz")) != sorted(names):
        raise RuntimeError("missing or extra output")
    hashes = {n:sha256((out/n).read_bytes()).hexdigest() for n in names}
    (args.output/"receipt.json").write_text(json.dumps(dict(accepted=True,
        scope="collection only, no motion verdict",files=hashes),indent=2))


if __name__ == "__main__":
    main()
