"""Score static ideal-mode D2 separately from the original D2 plant."""
from pathlib import Path
import json
import sys

import numpy as np

from workbench.research.support.go2_gen2_ideal_plan import ideal_plan
from workbench.tools.bench.runner import verify
from workbench.tools.bench.evidence import digest,write_json
from .go2_gen2_pair import GPU, require, costs, STAND, NATIVE
from .go2_gen2_dynamics import STAND_FILE
from .go2_robust_acceptance_trials import rescore

PLAN = "a484c39da64c1d3826eb6ca7bc121ea153b9273a68595062351a751e0fe559cc"


def inspect(job):
    m = verify(job)
    require(m["executor"]["gpu_uuid"]==GPU and m["complete"] and m["accepted"]
            and m["scope"]["optimized"] and m["inputs"]["cases"]["."]["sha256"]==PLAN,
            "unexpected job")
    data = job/"work/trials"
    require(NATIVE in json.loads((data/"engine.json").read_text()).values(), "native assembly")
    require(digest(STAND_FILE)==STAND, "different Stand")
    with np.load(STAND_FILE) as z:
        stand = dict(z)
    files = json.loads((data/"receipt.json").read_text())["files"]
    cases = ideal_plan()
    require(len(files)==32 and set(files)=={c["name"]+".npz" for c in cases},"incomplete")
    scores = {}
    for c in cases:
        p = data/"results"/(c["name"]+".npz")
        require(digest(p)==files[p.name], "digest")
        with np.load(p) as z:
            require(json.loads(str(z["case"]))==dict(c,boot=True) and str(z["plan_hash"])==PLAN,
                    "wrong case")
            require(len(z["arm_log"])==len(z["write"]),"missing arm state")
            release = z["rows"][c["n"],10:14].tolist() if len(z["rows"])>c["n"] else None
        scores[c["name"]]=dict(release_loads_n=release,
            **rescore(p,c,stand,"D2",windows=[(150,350)]))
    return scores


if __name__ == "__main__":
    job = Path(sys.argv[1])
    scores = inspect(job)
    write_json(job.parent/"ideal-f.json",scores)
    write_json(job.parent/"ideal-timing.json",costs(job))
    print(sum(x["status"]=="PASS" for x in scores.values()), "of 32, diagnostic only")
    for name,item in scores.items():
        if item["status"]!="PASS":
            print(name,item["reason"],item["first_violation"])
