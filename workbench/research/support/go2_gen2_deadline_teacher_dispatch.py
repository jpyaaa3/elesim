"""Resume the public loaded teacher comparison under the GPU1 supervisor."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
import fcntl
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import time


GPU = "GPU-bad354e5-f275-d990-caab-8aa0025827d1"
PINS = {226101:"55d6499a6de3b393315d29f061bc964d1f66788c1541f8a5d17cedf0872b941e",
        226102:"fd78c509dc0bb3f218706bf2d540dde872427c2f65a0af959285942db1380db8"}
SUPPORT = "workbench/research/support"
EXPERIMENTS = "workbench/research/experiments/"
TARGET = "go2_gen2_phase_worker.py"
STUDY = 1235
# The first 1234 student panels finished even though the paired runners exited
# before physics. Bind the original receipts, including every NPZ hash.
RETAINED = {
    (226101, "g"): (1234, "3e5c7e51cb4f738d40ea26a41df328e3e9f06cc6b91e2341c666db18d4b08c7c"),
    (226101, "h"): (1234, "122a6062cc7a29cae2c85fad35cddac7ca886e711b00e26b7542f335871afea6"),
}


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def read(path):
    require(not path.is_symlink() and path.is_file(), "invalid receipt "+str(path))
    return json.loads(path.read_bytes())


def pin(path):
    require(not path.is_symlink() and path.is_file(), "indirect input "+str(path))
    return sha256(path.read_bytes()).hexdigest()


def store(path, obj):
    with path.open("x") as f:
        json.dump(obj, f, sort_keys=True, allow_nan=False, default=lambda v:v.tolist())


def spec(tag):
    require(bool(re.fullmatch("[12][gh][01]",tag)), "bad teacher unit")
    sid, load, follow = tag
    seed = 226100+int(sid)
    arms = ["a"+load+str(j) for j in ((1,2,3) if follow=="1" else (0,))]
    panel, state = RETAINED.get((seed,load), (STUDY,None))
    if follow=="0" and state is None:
        arms.append("d2"+load)
    name = f"v2-teacher{STUDY}"+tag
    parent = f"v2-control1206{sid}0"
    if follow=="1":
        parent = name[:-1]+"0"
    elif sid=="2":
        parent = f"v2-teacher{STUDY}1{load}0"
    return dict(study=STUDY,tag=tag,kit=name,seed=seed,load=load,require=parent,
                tasks={f"teacher{STUDY}{sid}"+a:"plans/"+a+".json" for a in arms},
                meta=PINS[seed],training=False,promote=False,gpu=1,uuid=GPU,
                d2_study=panel, retained_state=state)


def metadata(root, request):
    meta = read(root/"meta.json")
    raw = {k:v for k,v in meta.items() if k!="sha256"}
    require(sha256(json.dumps(raw,sort_keys=True,allow_nan=False).encode()).hexdigest()
            == meta["sha256"] == request["meta"] and meta["seed"] == request["seed"]
            and not meta["train"] and not meta["promote"] and len(meta["scenes"])==8,
            "unregistered teacher input")
    return meta


def layout(meta, plan):
    files = meta["files"]
    prefix = "common/"
    result = {k[len(prefix):]:k for k in files if k.startswith(prefix)}
    require(len(result)==1062 and plan in files, "invalid teacher source count or clock")
    if plan.startswith("plans/a"):
        for name in files:
            if name.startswith("extra/"):
                result[EXPERIMENTS+name[6:]] = name
        require(len(result)==1066, "unexpected teacher extensions")
    else:
        require(plan in ("plans/d2g.json","plans/d2h.json"), "unauthorized D2 input")
        result[EXPERIMENTS+TARGET] = "d2/"+TARGET
    tree = {k:files[v] for k,v in result.items()}
    stamp = sha256(json.dumps(tree,sort_keys=True,separators=(",",":")).encode()).hexdigest()
    result["plans/d2.json"] = plan
    return result, stamp


def stage(root, folder, meta, plan):
    entries, stamp = layout(meta,plan)
    folder.mkdir(exist_ok=False)
    for dest, original in entries.items():
        source, target = root/original, folder/dest
        require(not Path(dest).is_absolute() and ".." not in Path(dest).parts
                and pin(source)==meta["files"][original],"changed teacher input")
        target.parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(source,target)
    return stamp


def arguments(bundle, stamp, case):
    support = bundle/SUPPORT
    return [sys.executable,"-Bu",str(support/"go2_gen2_deadline_teacher_bench.py"),
            "--rehost",str(support/"go2_gen2_deadline_rehost.py"),"--cases",case,
            "--source",stamp]


def execute(base, kit, request, *, dry=False):
    from ..analysis.go2_gen2_deadline_teacher_result import d2_verified, pair
    top = base.with_name("go2-gen2-v2-field413")
    bundle = base/f"v2-scholar{STUDY}"
    root = bundle/("dr"+str(request["seed"]))
    meta = metadata(root, request)
    require(request == spec(request["tag"]) and kit == base/request["kit"]
            and Path(meta["mount"]) == top/meta["checkpoint"] and pin(top/meta["checkpoint"]) == meta["actor"],
            "changed teacher tasks or v10")
    if not dry:
        job = read(base/"v2-deadline968"/kit.name/"job.json")
        require(os.environ["GO2_BOARD"]=="1" and os.environ["GO2_UUID"]==GPU and job["gpu"]==1
                and job["uuid"]==GPU and job["trials"]==list(request["tasks"])
                and job["require"]==[request["require"]] and os.path.samefile(8,top/"go2-gen2-gpu1.lock"),
                "not registered in the active lane")
        fcntl.flock(8,fcntl.LOCK_EX | fcntl.LOCK_NB)
        if request["require"].startswith("v2-teacher"):
            prior = base/request["require"]
            earlier = read(prior/"paired.json")
            require(earlier["input_match"] and earlier["kit"]==prior.name, "different warm start in pilot pair")
            subprocess.run(["sha256sum","--quiet","-c","review.ok"],cwd=prior, check=True)
    tasks = request["tasks"]
    selected = sorted((row["index"],key) for key,row in meta["scenes"].items()
                      if row["a_plan"] in tasks.values())
    require([i for i,_ in selected] == ([0] if request["tag"][-1]=="0" else [1,2,3]), "different cohort")
    panel = request["d2_study"]
    student = f"teacher{panel}{request['tag'][0]}d2{request['load']}"
    if request["retained_state"]:
        require(pin(top/("jobs-"+student)/"state.json") == request["retained_state"],
                "changed retained panel")
    if student not in tasks:
        for _,scene in selected:
            proof = d2_verified(root,top,scene,request["seed"],study=panel)
            require(proof["job"] == student, "different retained job")
    for name in tasks:
        require(not any(x.exists() or x.is_symlink() for x in (top/name,top/("jobs-"+name))),
                "never repeat a capture")
    def capture(item):
        name,plan = item
        folder=top/name
        stamp=stage(root,folder,meta,plan)
        cmd=arguments(bundle,stamp,meta["files"][plan])
        env=dict(os.environ, PYTHONPATH=".:payload/runtime/docker/sim/app:payload/runtime/common/protocol")
        start=time.time()
        print("checking" if dry else "starting",name,flush=True)
        with (kit/(name+(".dry.log" if dry else ".log"))).open("x") as log:
            result=subprocess.run(cmd+(["--dry"] if dry else []),cwd=folder,env=env,stdout=log,
                                  stderr=subprocess.STDOUT,pass_fds=() if dry else (8,))
        if dry and result.returncode==0:
            # Only the freshly staged, run-owned, fully verified dry copy.
            entries,_=layout(meta,plan)
            require({str(p.relative_to(folder)):pin(p) for p in folder.rglob("*") if p.is_file()}
                    == {dst:meta["files"][src] for dst,src in entries.items()}, "unexpected dry files")
            shutil.rmtree(folder)
        print("finished",name,result.returncode,round(time.time()-start,2),flush=True)
        return result.returncode
    with ThreadPoolExecutor(max_workers=2) as pool:
        codes=list(pool.map(capture,tasks.items()))
    require(not any(codes),"failed acquisition "+str(codes))
    if dry:
        return
    results=[pair(root,top,scene,request["seed"],study=STUDY,d2_study=panel) for i,scene in selected]
    report=dict(kit=kit.name, seed=request["seed"], training=False, promote=False,
                input_match=all(r["matched_start"] for r in results), results=results)
    store(kit/"paired.json",report)
    files=["files.sha256","paired.json"]
    for name in sorted(set(tasks) | {student}):
        run=top/("jobs-"+name)
        folder=run/"optimized/work/trials"
        files.extend([run/"state.json",run/"optimized/manifest.json",folder/"receipt.json",
                      folder/"engine-audit.json",folder/"engine.json",*sorted((folder/"results").glob("*.npz"))])
    with (kit/"review.ok").open("x") as f:
        for file in files:
            f.write(f"{pin(kit/file)}  {file}\n")
    print("input match",report["input_match"],"diagnostics",[r["outcome"] for r in results],flush=True)
    require(report["input_match"], "A and D2 inputs differ")


if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("kit",type=Path)
    parser.add_argument("--dry",action="store_true")
    args=parser.parse_args()
    folder=args.kit.resolve()
    execute(folder.parent,folder,read(folder/"request.json"),dry=args.dry)
