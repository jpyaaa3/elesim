"""Paired, post-hoc analysis of the fixed #24 proposal across two public seeds."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from . import go2_teacher96_collection as c
from . import go2_teacher96_compare as score


def _check(a, proof, rank, source, original, receipt):
    refine = score._refine_module()
    from ..experiments import go2_teacher96_scale as study
    knots = study.proposal(receipt)
    c.require(a.manifest["inputs"]["scale"]["."]["sha256"]==study.PROPOSAL
              and proof["proposal"]==study.PROPOSAL and proof["rank"]==rank
              and proof["source"]==source and a.result["ranks"]==str(rank)
              and a.receipt["scope"]=="frozen local action response", "wrong scale registration")
    files=["P.npz"]+[f"pct-{value:03d}{suffix}.npz" for value in study.PERCENT
                    for suffix in ("","-replay")]
    c._trial_files(a,rank,files)
    folder=a.root/f"work/trials/{rank:03d}"
    ref,_=score._data(original,source)
    p,_=score._data(folder/"P.npz")
    start=refine.BEGIN
    base=score._evaluate(ref,p,start,start+8,False)
    c.require(not base["changed_from_original"] and not base["passed"], "different parent")
    study.onset(p["robust_feedback"],p["robust_phase"])
    results=[]
    for value in study.PERCENT:
        name=f"pct-{value:03d}"
        t,pin=score._data(folder/(name+".npz"))
        r,_=score._data(folder/(name+"-replay.npz"))
        d=score._evaluate(p,t,start,start+8,True)
        score._evaluate(p,r,start,start+8,True)
        c.require(d["prefix_equal"] and not score._compare_motion(t,r)
                  and all(np.array_equal(t[k],r[k]) for k in score.TEACHER),
                  "different prefix or replay")
        applied=score._deployment(refine,t,knots*(value/100.))
        c.require(applied==proof["fractions"][str(value)],"mismatched fraction")
        if not value:
            c.require(not score._compare_motion(p,t) and not applied["applied"],"nonzero baseline")
        if rank==24 and value==100:
            previous,_=score._data(receipt.parent/"024/action.npz")
            c.require(not score._compare_motion(previous,t)
                      and all(np.array_equal(t[k],previous[k]) for k in score.TEACHER),
                      "the original recovery was not reproduced")
        stop=d["stops"][-1] or {}
        track=d["tracking"]["windows"][-1].get("active_pct") or {}
        results.append(dict(rank=rank,percent=value,**applied,passed=d["passed"],
                            balance=d["balance"],stand=d["stand"],command=d["command"],
                            vx_pct=track.get("vx"),wz_pct=track.get("wz"),
                            roll_deg=d["roll_deg"],pitch_deg=d["pitch_deg"],
                            recovery_ticks=d["recovery_ticks"],stop_mm=stop.get("stop_peak_mm"),
                            stance_mm=stop.get("stance_center_mm"),sha256=pin))
    return results


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for field in ("base","results","receipt","out"):
        p.add_argument("--"+field,type=Path,required=True)
    a=p.parse_args()
    panels,sources=c._originals(a.base)
    data=[]
    for rank in (24,36):
        row=c.bench.rows()[rank-1]
        key=c.bench.panel(row)
        job,=a.results.glob("scale-*-"+key)
        run=c._attempt(job,key,"scale",panels[key][1],sources)
        data.extend(_check(run,run.receipt["scale"],rank,row["sha256"],
                           a.base/row["relative_to_bound320"],a.receipt))
    a.out.mkdir(parents=True,exist_ok=False)
    with (a.out/"fractions.csv").open("x",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)
    print(json.dumps([[r["rank"],r["percent"],r["passed"],r["vx_pct"]] for r in data]))


if __name__=="__main__":
    main()
