"""Counterfactual policy inputs on measured states. No closed-loop credit."""
import json
from pathlib import Path
import sys

import numpy as np

from .go2_gen2_screen import (_recorded_outputs, replay, STAND_FILE, STAND, digest,
                              require, write_json, verify, GPU)
from ..experiments.go2_robust_factor_design import COMMANDS


def difference(targets, other):
    require(targets.shape == other.shape and targets.shape[1] == 50
            and np.isfinite(targets).all() and np.isfinite(other).all(), "motor timeline")
    np.testing.assert_array_equal(targets[:,:2], other[:,:2])
    np.testing.assert_array_equal(targets[:,26:38], other[:,26:38])
    gap = np.max(abs(targets[:,38:]-other[:,38:]), axis=1)
    require(gap[0] <= 1e-10, "noncausal encoder change")
    hits = np.flatnonzero(gap > 1e-10)
    return dict(first=int(hits[0]) if len(hits) else None, ticks=len(hits),
                peak_by_mode=[float(gap[targets[:,1]==k].max(initial=0)) for k in (0,1)])


def audit(root):
    job=root/"jobs-terminal02/optimized"
    m=verify(job)
    require(m["accepted"] and m["executor"]["gpu_uuid"]==GPU and digest(STAND_FILE)==STAND,
            "unverified public screen")
    folder=job/"work/trials"
    files=json.loads((folder/"receipt.json").read_text())["files"]
    with np.load(STAND_FILE) as s:
        ref=s["feet"]
    report={}
    for label in ("dr226101","dr226102"):
        weights=root/("jobs-"+label)/"optimized/work/trials/results"/(label+"-v3.npz")
        for key in COMMANDS:
            path=folder/"results"/(label+"-axis-"+key+".npz")
            require(digest(path)==files[path.name],"different trial")
            with np.load(path) as z:
                c=json.loads(str(z["case"]))
                require(c["dynamic"] and c["key"]==key and c["robust"]["sha256"]==digest(weights)
                        and c["gen2_screen"]==label and "ablate" not in c,"wrong actor")
                replay(z,weights,ref)
                alt=_recorded_outputs(z,weights,ref,encoder_rate=True)
                np.testing.assert_array_equal(alt["rl_index"],z["rl_index"])
                report[path.stem]=difference(z["robust_targets"],alt["robust_targets"])
    write_json(job.parent/"encoder-shadow.json",report)
    return report


if __name__=="__main__":
    rows=audit(Path(sys.argv[1]))
    print(len(rows),sum(r["ticks"]>0 for r in rows.values()),
          np.max([r["peak_by_mode"] for r in rows.values()],axis=0))
