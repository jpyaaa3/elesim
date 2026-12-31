"""Check previously successful WQ inputs that also activate release retry."""
from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np

from .go2_robust_acceptance_registry import checked_path, read, require
from .go2_robust_acceptance_trials import check_condition
from .go2_robust_pitch_training import PLAN, INITIAL
from .go2_robust_retry_release import audit

PUBLIC = "15539de8974fe62007649157a6130e6c1a72d08cd4c60aaa94e4e56dbd0e2e4c"
SCORES = "25ff2156d463e128bc419a17953d2f2b3dcd086fc1249146785f52d8de2d03af"
BASE = "05f0c997574049c8428442fdff33be4745d290d9e8a3dcf30767987216d45e39"
DOMAIN = "domain-6-WQ-active"


def guards(root):
    folder = root/"xb01"
    prior = read(checked_path(folder,"plans/xb01.json",PLAN))
    c, = [x for x in prior if x["name"]=="dr-1216201-b0-p61-s0"]
    trial = checked_path(folder,"results/"+c["name"]+".npz",BASE)
    with np.load(trial, allow_pickle=False) as z:
        require(not z["robust_targets"][:,2:26].any() and not z["rl_options"][:,2].any()
                and str(z["plan_hash"])==PLAN and not str(z["fault"])
                and z["rows"][-100:,9].all(), "expected successful zero-action guard")
    row = {k:v for k,v in c.items() if k!="branch" and not k.startswith("train_")}
    require(c["robust"]["sha256"]==INITIAL, "unexpected first update")
    row.update(split="development", name="guard-p61",
               robust={k:c["robust"][k] for k in ("mode","sha256","path")})
    check_condition(c,row)
    yield row,trial
    folder = root/"xf01"
    report = read(checked_path(folder,"checks/domains.json",SCORES))
    scores, = [k["scores"] for k in report["rows"] if k["condition"]==DOMAIN]
    for c in read(checked_path(folder,"plans/xf01.json",PUBLIC)):
        if c["condition"] != DOMAIN:
            continue
        label = c["name"].split("--")[-1]
        require(scores[label]["passed"], "expected successful WQ guard")
        yield c,checked_path(folder,"results/"+c["name"]+".npz",scores[label]["sha256"])


def plan(root):
    rows = []
    for i,(c,_) in enumerate(guards(root)):
        for retry in ((False,True) if i%2==0 else (True,False)):
            name = c["name"] + ("--retry" if retry else "--base")
            rows.append(dict(c,name=name,retry_release=retry))
    require(len(rows)==8, "incomplete WQ controls")
    return rows


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    folder = parser.parse_args().folder
    old = {c["name"]+"--base":p for c,p in guards(folder.parent)}
    rows = audit(folder,registration=plan,controls=old)
    (folder/"checks/retry.json").write_text(json.dumps(rows,indent=2,allow_nan=False)+"\n")
    for row in rows:
        print(row["base"]["name"],row["effect"]["first_write"],
              [(row[k]["delay"],row[k]["rear_unloaded32"],row[k]["passed"]) for k in ("base","retry")])
