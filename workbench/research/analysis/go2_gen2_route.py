"""Separate stop quality from command starvation during a replay."""
import json
from pathlib import Path
import sys
import numpy as np
from .go2_gen2_stream import verify, digest, require, GPU, NATIVE
from .go2_robust_acceptance_trials import stand_window, measured_stop, velocity


def measure(z, ref):
    c = json.loads(str(z["case"]))
    n = c["n"]
    r, stage = z["rows"], z["stages"]
    require(not str(z["fault"]) and len(r) == n+221 and np.isfinite(r).all()
            and bool(z["boot"]) and not len(z["attempts"]), "incomplete replay")
    ready = measured_stop(r, ref)
    hold, issues = stand_window(ready[n+1:], n)
    active = r[:n, 56:59].any(1)
    withheld = active & (stage[:n] != "cts")
    speed = velocity(r)
    intervals = []
    starts = np.r_[0, np.where(np.diff(r[:n, 56:59], axis=0).any(1))[0]+1, n]
    for a, b in zip(starts, starts[1:]):
        if active[a]:
            intervals.append(dict(begin=int(a), end=int(b), command=r[a,56:59].tolist(),
                                  braking=int(withheld[a:b].sum()), mean=speed[a:b].mean(0).tolist()))
    return dict(**hold, issues=issues, peak=abs(r[:,4:6]).max(0).tolist(),
                active=int(active.sum()), braking=int(withheld.sum()), intervals=intervals)


def inspect(job, plan, stand):
    m = verify(job)
    require(m["complete"] and m["accepted"] and m["executor"]["gpu_uuid"] == GPU
            and m["inputs"]["cases"]["."]["sha256"] == digest(plan), "plan or device")
    d = job/"work/trials"
    require(NATIVE in json.loads((d/"engine.json").read_text()).values(), "engine")
    files = json.loads((d/"receipt.json").read_text())["files"]
    results = {}
    ref = dict(np.load(stand))
    for c in json.loads(plan.read_text()):
        p = d/"results"/(c["name"]+".npz")
        require(digest(p) == files[p.name], "output")
        with np.load(p) as z:
            require(json.loads(str(z["case"])) == dict(c, boot=True), "case")
            results[c["name"]] = measure(z, ref)
    require(len(results) == len(files), "missing case")
    return results


if __name__ == "__main__":
    job, plan, stand = map(Path, sys.argv[1:])
    results = inspect(job, plan, stand)
    (job.parent/"route.json").write_text(json.dumps(results, indent=2, allow_nan=False))
    for key, val in results.items():
        print(key, val["final_hold"], val["issues"], val["braking"], val["active"])
