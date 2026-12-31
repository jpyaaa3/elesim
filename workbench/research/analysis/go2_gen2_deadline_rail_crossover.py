"""Verify public rail crossover receipts, warm starts, actual commands and stops."""
from argparse import ArgumentParser
from io import BytesIO
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from . import go2_gen2_deadline_teacher_result as result
from .go2_gen2_deadline_transfer_pairs import require, contents
from .go2_gen2_deadline_tutor_report import releases
from ..support import go2_gen2_deadline_rail_crossover as rail
from ..support import go2_gen2_deadline_teacher_bench as bench

d = result.dispatch
judge = result.judge


def archived_files(kit,top,job,names):
    """Map just the acquisition paths covered by the scheduler's review."""
    remote = rail.binding.MOUNT
    work = Path("jobs-"+job)
    case = work/"optimized/work/trials"
    targets = {work/"state.json",work/"optimized/manifest.json",case/"receipt.json",
               case/"engine.json",case/"engine-audit.json"}
    targets.update(case/"results"/name for name in names)
    paths = {remote/path:top/path for path in targets}
    for name in ("files.sha256","collection.json"):
        paths[remote.with_name("go2-gen2-v2")/kit.name/name] = kit/name
    for line in (kit/"review.ok").read_text().splitlines():
        stamp,ref=line.split("  ")
        local=paths.pop(Path(ref),None)
        require(local is not None,"unknown or duplicate rail receipt")
        contents(local,stamp)
    require(not paths,"missing registered acquisition")


def paired(x, y):
    for k in ("links","g2_mass","held_model","held_centers","held_tensors","held_live",
              "g2_basis","g2_passive","arm_joint_names","arm0","arm_dq0","stand",
              "trim_warm","mu","rl_checkpoint","rl_updates","history0","prep","boot"):
        require(np.array_equal(x[k],y[k]),"changed initial input "+k)
    for k in ("held_samples","g2_support"):
        require(np.array_equal(x[k][:181],y[k][:181]),"different warm samples "+k)
    for k in ("rows","knee_z","rl_sensors"):
        require(np.array_equal(x[k][0],y[k][0]),"changed first observation "+k)
    n = min(len(x["write"]),len(y["write"]))
    require(np.array_equal(x["rows"][:n+1,56:],y["rows"][:n+1,56:])
            and np.array_equal(x["arm_target"][:n,1:],y["arm_target"][:n,1:]),
            "change outside the rail")


def metrics(z, row, pin):
    case = dict(row,boot=True)
    require(rail.digest(judge.metadata(z,"case"))==rail.digest(case)
            and str(z["plan_hash"])==pin and str(z["rl_checkpoint"])==row["robust"]["sha256"]
            and int(z["rl_updates"])==10 and judge.metadata(z,"solver_meta")=={}
            and not z["history0"].any() and not z["prep"].any(),"different actor or panel")
    source = rail.source
    physical = SimpleNamespace(arm=source.frozen._targets(source.frozen.original(row)),
                               command=source.commanded(row,860))
    plant=judge.physical(SimpleNamespace(a=physical,d2=case),z)
    m=judge.motion.gates.score(case,z)
    x=z["rows"]
    common=judge.motion.score(case,x,str(z["fault"]),stages=z["stages"],evidence=z)
    judge.motion.crosscheck(common,m)
    phase=z["robust_phase"]
    settle=np.flatnonzero(phase[180:400]=="settle")
    hold=np.flatnonzero(phase[180:400]=="hold")
    return dict(name=row["name"],plant=plant,ticks=len(x)-1,passed=m["passed"],events=m["violations"],
                tracking=common["tracking"],balance=m["balance"],command=m["command"],
                functional=common["stop"]["functional"]["ok"],precise=m["precise_stand"],
                fault=str(z["fault"]),support=judge.support(x),
                rail_mm=1000*z["arm_measured"][179,0] if len(x)>180 else None,
                pre_pitch_deg=x[130:180,5].mean() if len(x)>180 else None,
                rear_low_ms=10*int(np.sum((x[180:204,12:14]<=5).all(1))) if len(x)>204 else None,
                settle_ms=10*int(hold[0]-settle[0]) if len(hold) and len(settle) else None,
                stops=releases(x))


def panel(base,seed,material):
    sid=seed-226100
    root=base/"v2-scholar1235"/f"dr{seed}"
    top=base/"v2-raw1234"
    kit=base/f"v2-rail1236{sid}"
    job=f"teacher1236{sid}d2h"
    plan="plans/d2h.json"
    meta=d.metadata(root,d.spec(f"{sid}h0"))
    batch=material["panel"]
    require(rail.digest(batch)==bench.RAIL[seed]==d.pin(kit/"panel.json") and
            contents(kit/d.TARGET)==material["worker"], "different registered crossover")
    finished=d.read(base/"v2-deadline968"/kit.name/"result.json")
    require(finished["state"]=="verified" and finished["code"]==0 and
            d.pin(kit/"review.ok")==finished["review"] and contents(kit/"run.rc").strip()==b"0",
            "incomplete collection")
    submission=result._read(base/"v2-deadline968"/kit.name/"job.json",finished["request"])
    require(submission["pin"]==d.pin(kit/"files.sha256") and submission["trials"]==[job]
            and submission["gpu"]==1 and submission["uuid"]==d.GPU,"unregistered rail job")
    for line in (kit/"files.sha256").read_text().splitlines():
        stamp,rel=line.split("  ")
        require(Path(rel).name==rel,"indirect kit file")
        contents(kit/rel,stamp)
    meta["files"][plan]=bench.RAIL[seed]
    meta["files"]["d2/"+d.TARGET]=d.pin(kit/d.TARGET)
    names={r["name"]+".npz" for r in batch}
    archived_files(kit,top,job,names)
    output=[]
    for row in batch:
        name=row["name"]
        data,ref=result._capture(top,meta,job,plan,name,names)
        if not output:
            require(d.read(kit/"collection.json")==dict(receipt=ref,training=False,promote=False),
                    "different rail collection receipt")
        control=next(r for r in d.read(root/plan) if r["key"]==row["key"] and r["switch"]==row["switch"])
        orig=result.d2_verified(root,top,control["scene"],seed,study=1233+sid)
        file=top/("jobs-"+orig["job"])/"optimized/work/trials/results"/(control["name"]+".npz")
        with np.load(BytesIO(contents(file,orig["sha256"])),allow_pickle=False) as x, np.load(BytesIO(data),allow_pickle=False) as y:
            paired(x,y)
            output.append(dict(control=metrics(x,control,orig["plan"]),changed=metrics(y,row,ref["plan"]),
                               receipts=[orig,ref],seed=seed))
    return output


if __name__=="__main__":
    cli=ArgumentParser()
    cli.add_argument("base",type=Path)
    cli.add_argument("seed",type=int,choices=tuple(d.PINS))
    args=cli.parse_args()
    report=panel(args.base,args.seed,rail.prepare(args.base)[args.seed])
    print(json.dumps(report,sort_keys=True,allow_nan=False,default=lambda v:v.tolist()))
