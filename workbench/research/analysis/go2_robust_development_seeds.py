"""Aggregate the same six public conditions without counting the baseline twice."""
from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np

from .go2_robust_acceptance_registry import digest, fingerprint, read, require
from .go2_robust_compare import compare


def combine(root):
    groups = []
    for job, seed in (("ca01",1216201),("ca02",1216202)):
        folder = root/job
        report = compare(folder, zero=root/"vc11")
        require(digest(report)==digest(read(folder/"checks/assessment.json")), "verdict changed")
        table = {(r["condition"],r["role"]):r for r in report["rows"]}
        roles = ["off",f"nominal-{seed}",f"dr-{seed}"]
        require(set(table)=={(str(i),k) for i in range(6) for k in roles}, "wrong roster")
        groups.append((roles, table))
    rows = []
    for i in range(6):
        choices = []
        for roles, table in groups:
            choices.extend(table[str(i),role] for role in roles)
        for field in ("initial_hash","command_hash","environment_hash","release"):
            require(len({r[field] for r in choices})==1, "unmatched "+field)
        require(all(r["independent"] and r["solver_free"] for r in choices),"solver involvement")
        require(all(r["effect"]["applied"] and r["effect"]["next_tick"]
                    for r in choices if r["role"]!="off"),"missing actual intervention")
        for j in (1,2):
            job=f"ca0{j}"
            path=root/job/"results"/f"{job}-{i}-off.npz"
            require(fingerprint(path)==choices[3*(j-1)]["sha256"], "wrong control")
            with np.load(path,allow_pickle=False) as z:
                raw = {k:z[k] for k in ("rows","write","trace","landing_log","stages","route_log")}
                case = json.loads(str(z["case"]))
                if j==1:
                    old = raw
                else:
                    for key in raw:
                        np.testing.assert_array_equal(raw[key], old[key])
        rows.append(dict(condition=i,command=case["key"],domain=case["domain"],
                         release=case["n"],scores={r["role"]:r for r in choices}))
    base = {x["condition"] for x in rows if x["scores"]["off"]["status"]=="PASS"}
    summary = {}
    for role in rows[0]["scores"]:
        good = {x["condition"] for x in rows if x["scores"][role]["status"]=="PASS"}
        summary[role]=dict(passed=len(good),rescued=sorted(good-base),lost=sorted(base-good))
    return dict(public_development_only=True,summary=summary,rows=rows)


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    root=parser.parse_args().root
    data=combine(root)
    (root/"checks/development_seeds.json").write_text(json.dumps(data,allow_nan=False,indent=2)+"\n")
    print(data["summary"])
    for x in data["rows"]:
        print(x["condition"],x["command"],x["release"],
              [(s.get("final_hold"),s["reason"],round(s["roll"],2)) for s in x["scores"].values()])
