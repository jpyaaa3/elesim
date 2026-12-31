"""Regrade archived public motion only, leaving original receipts untouched."""
from pathlib import Path
import json
import sys
from collections import Counter

import numpy as np

from .go2_robust_acceptance_independent import _motion
from .go2_gen2_screen import STAND, STAND_FILE, digest, require, rescore
from .go2_gen2_public_record import frozen, ROLES
from ..support.go2_gen2_screen import ALIGNED_PANELS, resolve
from ..support.go2_gen2_criteria import criteria


def regrade(root):
    require(digest(STAND_FILE) == STAND, "Stand changed")
    with np.load(STAND_FILE) as raw:
        ref = dict(raw)
    weights = {k: digest(Path(v)) for k,v in resolve(root/"arm16").items()}
    for trial in ("support16", "arm16"):
        public = root/trial/"plans/public.json"
        require(digest(public) == ALIGNED_PANELS[trial], "unregistered panel")
        job = root/("jobs-"+trial)
        prior = json.loads((job/"screen.json").read_text())
        folder = job/"optimized/work/trials"
        hashes = json.loads((folder/"receipt.json").read_text())["files"]
        report = {}
        counts = Counter()
        for case in json.loads(public.read_text()):
            key = case["name"]
            require(set(prior[key]) == ROLES, "missing role")
            report[key] = {}
            for tag, old in prior[key].items():
                role = "D2" if tag=="base" else "off" if tag.startswith("off") else "candidate"
                path = folder/"results"/(tag+"-"+key+".npz")
                require(digest(path)==old["sha256"]==hashes[path.name], "rollout changed")
                if role != "D2":
                    parent = "dr"+tag[3:] if role=="off" else tag
                    with np.load(path) as z:
                        require(weights[parent]==old["weights"]==str(z["rl_checkpoint"]), "different parent")
                legacy = rescore(path, case, ref, role)
                require(legacy["status"]==old["status"] and
                        [list(x) for x in legacy["violations"]]==old["violations"], "legacy mismatch")
                if case["tail"] != criteria(case).tail:
                    new = dict(status="UNVERIFIED", reason="missing 300-tick return")
                else:
                    new = rescore(path, case, ref, role, v2=True)
                    with np.load(path) as z:
                        _motion(z, case, new, ref)
                report[key][tag] = dict(sha256=old["sha256"], legacy=old["status"], motion=new)
                counts[old["status"]+"->"+new["status"]] += 1
        require(sum(counts.values())==len(hashes)==len(prior)*len(ROLES), "coverage")
        frozen(root/(trial+"-motion-v2.json"), dict(weights=weights, counts=counts, records=report))
        print(trial, counts, flush=True)


if __name__ == "__main__":
    regrade(Path(sys.argv[1]))
