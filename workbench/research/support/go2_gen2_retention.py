"""Recover distinct exposed training failures without exploration noise."""
from pathlib import Path
import json
import sys
from .go2_gen2_screen import ALIGNED_BLOCKS, digest

# AQ at 160/230 is already in the 16-case public screen.
EXPOSED = {
    "dr226101-0-11-1": "retain-AQ-164",
    "nom226102-2-13-1": "retain-AQ-152",
    "dr226101-1-5-1": "retain-AE-461",
    "dr226102-1-6-1": "retain-WE-175",
    "dr226101-1-0-1": "joint-AQ-193",
}


def materialize(root):
    keep = {}
    for tag, expected in ALIGNED_BLOCKS.items():
        plan = root/"paired-aligned-v3"/tag/"plans/d2.json"
        if digest(plan)!=expected:
            raise ValueError("changed exploration plan")
        for c in json.loads(plan.read_text()):
            if c["name"] in EXPOSED:
                name = EXPOSED[c["name"]]
                if c.get("dynamic") or c["gen2_walk_support"]!="gravity" or c["gen2_terminal"]!="angular135":
                    raise ValueError("changed treatment")
                for key in ("branch","train_block","train_budget","credit_mode","robust","split","stratum"):
                    del c[key]
                keep[name] = dict(c,name=name)
    if set(keep)!=set(EXPOSED.values()):
        raise ValueError("missing exposed case")
    return [keep[k] for k in sorted(keep)]


if __name__=="__main__":
    print(json.dumps(materialize(Path(sys.argv[1])),sort_keys=True))
