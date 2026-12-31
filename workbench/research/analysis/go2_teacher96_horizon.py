"""Retrospective audit of fixed support forecasts, using only the parent response.

Future frames are read by this analysis only. A mismatch under the unmodified
controller is not evidence of physical impossibility under a different controller.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from . import go2_teacher96_authority as authority
from . import go2_teacher96_forces as packets


def lifetime(x):
    """Duration in ticks, right censored at the end of the supplied window."""
    matches = (x == x[0]).reshape(len(x), -1).all(axis=1)
    return int(np.argmax(np.r_[~matches, True]))


def inspect(obs, phases, confirmed, contact_plan, normal):
    """Each planned GRF is held for two physical ticks in this diagnostic."""
    packets.require(obs.shape == (24,52) and phases.shape == (24,) and confirmed.shape == (24,4)
                    and normal.shape == (2,12,4) and np.isfinite(normal).all()
                    and contact_plan.shape == (12,4) and np.all(contact_plan == confirmed[0])
                    and confirmed[0].sum() >= 2, "missing response or mismatched starting pose")
    loaded = obs[:,12:16] > 5.
    result = dict(support=lifetime(confirmed), load=lifetime(loaded),
                  command=lifetime(obs[:,:3]), mode=lifetime(phases))
    result["plan"] = min(result.values())
    # This clock excludes *new* uses. The already-written odd hold can remain.
    result["decisions"] = (min(result["plan"],8)+1)//2
    proposed = np.repeat(normal.clip(min=0.), 2, axis=1)
    for j, label in enumerate(("low","high")):
        p = proposed[j]
        result[label+"_total_ns"] = float(p.sum()*.01)
        result[label+"_unloaded_ns"] = float(p[~loaded].sum()*.01)
        result[label+"_unconfirmed_ns"] = float(p[~confirmed].sum()*.01)
    return result


def summarize(rows):
    group = dict(n=len(rows))
    if not rows:
        return group
    for key in ("support","load","command","mode","plan","decisions"):
        d = np.array([r[key] for r in rows])
        group[key] = dict(median=float(np.median(d)), counts=np.bincount(d).tolist(),
                          under_8=int((d < 8).sum()), full=int((d == 24).sum()))
    for label in ("low","high"):
        total = sum(x[label+"_total_ns"] for x in rows)
        for kind in ("unloaded","unconfirmed"):
            part = sum(x[label+"_"+kind+"_ns"] for x in rows)
            group[label+"_"+kind] = part/total if total else None
    return group


def audit(base, inventory, results):
    registry = packets.inventory(inventory)
    report = packets.analyze(results, registry)
    packets.require(not report["summary"]["repeated_state_output_disagreements"],
                    "inconsistent duplicated state")
    rows, excluded = [], []
    keys = {(q["file_index"],q["tick"]) for q in report["queries"]
            if not q["duplicate_state"] and q["paired"]}
    for info in report["manifest"]:
        rec = registry[info["rank"]]
        d = authority._capture(info)
        tape, obs, _, _, phases, _, live, _ = authority._load(base,rec)
        for i, t in enumerate(d["tick"]):
            if (info["file_index"], t) not in keys:
                continue
            authority._validate_packet(tape,d,i)
            meta = dict(rank=info["rank"], sha256=rec["sha256"], tick=int(t), phase=phases[t])
            if live[t].sum() < 2 or t+24 > len(obs):
                excluded.append(meta)
                continue
            sl = slice(t,t+24)
            normal = d["forces"][i,:,:, :,2]*d["loads"][i]
            rows.append(dict(meta,**inspect(obs[sl],phases[sl],live[sl],d["contacts"][i],normal)))
    packets.require(len(rows)+len(excluded)==len(keys), "lost state")
    return rows, dict(paired=len(keys),excluded=excluded,applied=False,training=False,
                      all=summarize(rows),walk=summarize([r for r in rows if r["phase"]=="walk"]),
                      other=summarize([r for r in rows if r["phase"]!="walk"]))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("base","inventory","out"):
        parser.add_argument("--"+key,type=Path,required=True)
    parser.add_argument("--results",type=Path,action="append",required=True)
    a=parser.parse_args()
    rows,report=audit(a.base,a.inventory,a.results)
    a.out.mkdir(parents=True,exist_ok=False)
    (a.out/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    with (a.out/"horizons.csv").open("x",newline="") as stream:
        if rows:
            writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    print(json.dumps(report["all"],allow_nan=False))


if __name__=="__main__":
    main()
