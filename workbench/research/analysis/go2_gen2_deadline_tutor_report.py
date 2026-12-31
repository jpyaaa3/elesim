"""Summarize paired, already exposed MPPI and v10 captures, including incomplete panels.

Use the same PYTHONPATH as the teacher result verifier. Missing or unverified
files never count as a failed policy. A control at k acts on row k+1.
"""
from argparse import ArgumentParser
from collections import Counter
from io import BytesIO
import json
from pathlib import Path

import numpy as np

from . import go2_gen2_deadline_teacher_result as result
from .go2_gen2_deadline_transfer_pairs import contents, require
from ..experiments.go2_gen2_teacher_audit import TICK_COLUMNS


def intervals(mask):
    """Inclusive start, exclusive end in controller ticks."""
    return np.flatnonzero(np.diff(np.r_[False,mask,False])).reshape(-1,2).tolist()


def interventions(ticks):
    flags = ticks[:,TICK_COLUMNS.index("recovery")]
    require(np.isin(flags, np.arange(8)).all(), "unknown intervention")
    return {name:intervals((flags & bit) != 0) for bit,name in
            ((1,"walking"),(2,"stand"),(4,"brake_step"),(7,"any"))}


def releases(rows):
    """Use fixed pre-release and post-release spans. Never pad a short trajectory."""
    require(np.array_equal(rows[:,0],np.arange(len(rows))), "non-contiguous physical clock")
    body = result.judge.motion.gates.velocity(rows)
    ready,_ = result.judge.motion.stop_gate._dynamics(rows,560,result.judge.motion.RANDOM)
    items = []
    for start,end in ((180,400),(560,860)):
        if start >= len(rows):
            items.append(None)
            continue
        last = min(end,len(rows)-1)
        stop = ready[start+1:last+1]
        delta = rows[start:last+1,1:3]-rows[start,1:3]
        items.append(dict(start=start, observed=last-start,
                          velocity_before=body[start-24:start].mean(0).tolist(),
                          velocity_after=body[start:start+10].mean(0).tolist() if last>=start+10 else None,
                          initial_support_n=rows[start,10:14].tolist(),
                          max_excursion_mm=float(np.linalg.norm(delta,axis=1).max()*1000),
                          terminal_hold=int(np.logical_and.accumulate(stop[::-1]).sum())
                          if last==end else None))
    return items


def recover(root, top, seed, scene, item, a_study, d2_study):
    report = result.pair(root,top,scene,seed,study=a_study,d2_study=d2_study)
    for role in ("A","D2"):
        ref = report["receipts"][role]
        path = top/("jobs-"+ref["job"])/"optimized/work/trials/results"/(item[role.lower()]+".npz")
        with np.load(BytesIO(contents(path,ref["sha256"])),allow_pickle=False) as data:
            report[role]["releases"] = releases(data["rows"])
            if role=="A":
                report[role]["interventions"] = interventions(data["teacher_ticks"])
    return report


def check_unit(base, top, kit):
    """Match the scheduler's receipts after relocating the acquisition directory."""
    job = base/"v2-deadline968"/kit.name
    final = result._read(job/"result.json")
    require(final["code"] == 0 and final["state"] == "verified"
            and contents(kit/"run.rc").strip() == b"0", "unverified scheduling unit")
    info = result._read(job/"job.json",final["request"])
    marks = contents(kit/"review.ok",final["review"]).decode().splitlines()
    request = result._read(kit/"request.json")
    require(info["gpu"]==1 and info["uuid"]==result.dispatch.GPU
            and info["kit"]==kit.name==request["kit"] and info["trials"]==sorted(request["tasks"])
            and request["training"] is request["promote"] is False, "different GPU1 registration")
    local = contents(kit/"files.sha256",info["pin"]).decode().splitlines()
    require({line.split("  ")[1] for line in local}=={"request.json","run.sh"},
            "different public unit inputs")
    expected = {"files.sha256","paired.json"}
    for line in local + marks:
        digest, name = line.split("  ")
        path = Path(name)
        require(".." not in path.parts, "unsafe artifact path")
        if path.is_absolute():
            elements = path.parts
            offset = elements.index("go2-gen2-v2-field413")+1
            require(elements[offset].startswith("jobs-teacher"), "unknown receipt path")
            contents(top.joinpath(*elements[offset:]),digest)
        else:
            require(name in expected or line in local, "unknown local file")
            contents(kit/name,digest)
            expected.discard(name)
    require(not expected,"incomplete local receipt")
    return result._read(kit/"paired.json")["results"]


def analyze(base, student, teacher):
    top = base/"v2-raw1234"
    records,missing = [],[]
    for seed in sorted(result.dispatch.PINS):
        root = base/f"v2-scholar{teacher}"/f"dr{seed}"
        meta = result.dispatch.metadata(root,dict(meta=result.dispatch.PINS[seed],seed=seed))
        for scene,item in sorted(meta["scenes"].items(),key=lambda pair:pair[1]["a_plan"]):
            job = f"teacher{teacher}{seed-226100}"+Path(item["a_plan"]).stem
            if not (top/("jobs-"+job)).exists():
                missing.append(job)
                continue
            records.append(recover(root,top,seed,scene,item,teacher,student[seed-226101]))
    require(len(records)+len(missing)==16, "wrong number of registered pairs")
    reports = {}
    for path in sorted(base.glob(f"v2-teacher{teacher}*/paired.json")):
        for item in check_unit(base,top,path.parent):
            key = (item["seed"],item["scene"])
            require(key not in reports,"duplicate teacher observation")
            reports[key] = item
    for record in records:
        original = reports.pop((record["seed"],record["scene"]))
        for role in ("A","D2"):
            original[role]["releases"] = record[role]["releases"]
        original["A"]["interventions"] = record["A"]["interventions"]
        require(original==record, "local rescoring differs from GPU1")
    require(not reports,"missing registered pairs")
    return dict(training=False,promotion=False,exposed=True,missing=missing,records=records,
                outcomes=dict(Counter(r["outcome"] for r in records)))


if __name__=="__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("base",type=Path)
    parser.add_argument("--teacher",type=int,default=1235)
    parser.add_argument("--student",type=int,nargs=2,default=(1234,1235))
    args = parser.parse_args()
    print(json.dumps(analyze(args.base,args.student,args.teacher),sort_keys=True,allow_nan=False))
