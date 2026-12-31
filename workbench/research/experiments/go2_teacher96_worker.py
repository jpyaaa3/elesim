"""Isolated, collection-only bench entry points. Never updates a policy."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import runpy
import sys


def points(argv):
    """Solve at the event itself and at the closest feasible causal decision.

    Odd-tick event queries are geometry diagnostics only. Never schedule their
    actions retroactively or overwrite a skipped query with the earlier one.
    """
    from . import go2_teacher96_solver as solver
    from .go2_teacher96_action import confirmed_support
    import numpy as np
    args = argparse.ArgumentParser()
    args.add_argument("--base",type=Path,required=True)
    args.add_argument("--inventory",type=Path,required=True)
    args.add_argument("--out",type=Path,required=True)
    args.add_argument("--ranks",required=True)
    a=args.parse_args(argv)
    queries,env=solver.make_queries("gpu")
    result=[]
    for record in solver.inventory(a.inventory,a.ranks):
        tape=solver.Tape(a.base,record)
        k=int(record["tick"])
        def enabled(t):
            return (confirmed_support(tape.fb[t],tape.fb[t-1] if t else None,str(tape.phase[t])).sum()>=2
                    and not tape.sample(t)[1])
        decision=next((t for t in range(k//2*2,max(-1,k-49),-2) if enabled(t)),None)
        ticks=[k] if decision in (None,k) else [k,decision]
        packets=[solver.evaluate(tape,t,queries) for t in ticks]
        rank=int(record["rank"])
        meta=dict(rank=rank,event=k,decision=decision,eligible=bool(k%2==0 and enabled(k)),
                  source=record["sha256"],applied=False,budgets=solver.BUDGETS,
                  optimizer_sha256=solver._digest(solver.pympc_jax.__file__),
                  solver_sha256=solver._digest(solver.__file__),**env)
        path=a.out/f"points-{rank:03d}.npz"
        with path.open("xb") as stream:
            np.savez_compressed(stream,metadata=json.dumps(meta),
                                **{u:np.stack([packet[u] for packet in packets]) for u in packets[0]})
        result.append(dict(meta,sha256=sha256(path.read_bytes()).hexdigest(),filename=path.name))
        print(rank,k,decision,[list(p["status"]) for p in packets],flush=True)
    with (a.out/"receipt.json").open("x") as stream:
        json.dump(dict(accepted=True,scope="event and preceding decision only",applied=False,
                       training=False,promote=False,results=result),stream)


def force(argv):
    from . import go2_teacher96_solver as solver
    import numpy as np

    args = argparse.ArgumentParser()
    args.add_argument("--base", type=Path, required=True)
    args.add_argument("--inventory", type=Path, required=True)
    args.add_argument("--out", type=Path, required=True)
    args.add_argument("--ranks", required=True)
    a = args.parse_args(argv)
    solver.main(["--base",str(a.base),"--inventory",str(a.inventory),"--output",str(a.out),
                 "--ranks",a.ranks,"--backend","gpu"])
    result = {}
    for r in solver.inventory(a.inventory, a.ranks):
        p = a.out / f"rank-{int(r['rank']):03d}.npz"
        with np.load(p, allow_pickle=False) as data:
            meta = json.loads(str(data["metadata"]))
            n = len(data["tick"])
            if (not n or n != meta["full_queries"] or meta["source_sha256"] != r["sha256"]
                    or meta["backend"] != "gpu" or meta["applied"] or data["valid"].shape != (n,2)):
                raise ValueError("invalid teacher force capture")
            result[p.name] = dict(sha256=sha256(p.read_bytes()).hexdigest(),
                                  queries=n,valid=data["valid"].sum(0).tolist())
    with (a.out/"receipt.json").open("x") as f:
        json.dump(dict(accepted=True, scope="force capture only", applied=False,
                       training=False, promote=False, results=result),f,sort_keys=True)


def replay(argv):
    # Bind the original per-panel worker and its flat imports to exactly one source input.
    source = Path(argv[argv.index("--source")+1])
    plan = json.loads(Path(argv[argv.index("--plan")+1]).read_text())
    if len(plan) != 16 or any("train_block" in r or r["split"] not in
                             ("screen","surface_transport","train") for r in plan):
        raise ValueError("requires an intact registered inference panel")
    sys.path.insert(0,str(source))
    sys.argv = ["go2_gen2_run", *argv]
    runpy.run_path(str(source/"go2_gen2_run.py"), run_name="__main__")


if __name__ == "__main__":
    {"force":force,"points":points,"replay":replay}[sys.argv[1]](sys.argv[2:])
