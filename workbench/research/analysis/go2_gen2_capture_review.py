"""Paired diagnostics for the first supported step after the deceleration ramp."""
from hashlib import sha256
import json
from pathlib import Path
import sys
import numpy as np


def read(folder, key):
    report = json.loads((folder/"carry.json").read_text())
    if report["promote"] or not report["public_only"] or len(report["results"]) != 8:
        raise ValueError("invalid diagnostic scope")
    result = {}
    for path in sorted((folder/"optimized/work/trials/results").glob("*.npz")):
        with np.load(path,allow_pickle=False) as z:
            case = json.loads(str(z["case"]))
            k = case["key"]
            record = report["results"][k]
            if k in result or record["sha256"] != sha256(path.read_bytes()).hexdigest():
                raise ValueError("invalid diagnostic receipt")
            stages = z["stages"]
            places = [str(x) for x in stages if str(x).startswith("place_")]
            motion = record["motion"]
            rows = z["rows"]
            release = case["n"]
            rear = rows[release:,12:14].sum(axis=1)
            lost = longest = 0
            for force in rear:
                lost = lost+1 if force <= 5. else 0
                longest = max(longest,lost)
            result[k] = dict(case=case, prefix=rows[:release+1], plan=str(z["plan_hash"]),
                             metrics=dict(passed=record["passed"], bounded=record["evidence"]["bounded"],
                             reason=motion.get("reason"), fault=motion["fault"], roll=motion["roll"],
                             order=[str(x)[6:] for i,x in enumerate(stages)
                                    if i and str(x).startswith("place_") and x!=stages[i-1]],
                             pitch=motion["pitch"], first=places[0] if places else None,
                             rear_below_5N_ms=longest*10, held=int(z["held_transfers"]),
                             sha256=record["sha256"]))
    if set(result)!=set(report["results"]):
        raise ValueError("incomplete control "+key)
    return result


def compare(root,key,control='carry17',candidate='front39'):
    before,after = [read(root/("jobs-"+tag+key),key) for tag in (control,candidate)]
    if before.keys()!=after.keys():
        raise ValueError("different commands")
    rows={}
    for k,a in before.items():
        b=after[k]
        if a["case"]!=b["case"] or a["plan"]!=b["plan"]:
            raise ValueError("changed plant or command")
        np.testing.assert_array_equal(a["prefix"], b["prefix"])
        rows[k]=dict(before=a["metrics"],after=b["metrics"])
    return rows


if __name__=="__main__":
    root=Path(sys.argv[1])
    mode = sys.argv[2] if len(sys.argv)>2 else "front39"
    control,filename = {"front39": ("carry17","capture39-paired.json"),
                        "retry40": ("front39","retry40-paired.json")}[mode]
    results={key:compare(root,key,control,mode) for key in ("empty","tip","matched","cylinder")}
    with (root/filename).open("x") as out:
        json.dump(dict(promotion=False,diagnostic_only=True,results=results),out,indent=2,allow_nan=False)
    for key,rows in results.items():
        print(key,[(k,v["before"]["passed"],v["after"]["passed"]) for k,v in rows.items()
                   if not (v["before"]["passed"] and v["after"]["passed"])])
