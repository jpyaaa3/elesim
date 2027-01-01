"""GPU1-only diagnostic queue over ten verified, public replay panels.

Run from the staged repository on the original installed server. No change to
the Goal, existing job registry or releases. Each attempt has a fresh directory.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
from datetime import datetime, timezone
import fcntl
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import time
import traceback

from workbench.tools.bench.catalog import Plan, ROOT, Stage
from workbench.tools.bench.compose import ComposeExecutor
from workbench.tools.bench.evidence import write_json, inventory, digest
from workbench.tools.bench.runner import run, verify

GPU = "GPU-bad354e5-f275-d990-caab-8aa0025827d1"
IMAGE = "sha256:158b50f53ca8199ec83421f78dd807add41f97a531c3125c72f65bffdaf94d7d"
SERVICE = "svc-demo-sim-readiness-ff682c948f18f02a09da2a4a8415bfcc6b97bf92b2e638a28b2261fb36206ea6"
INSTALL = "3fc3487e-0788-4a76-a152-e485144b0d0b"
ENGINE = "5ab8fcd196b83ff89b84fdc62349d4d656442f8ea986aa57858658e2c1b0d03e"
LOADER = "b8b89f078ac587ed1f18a061c8a3bf523208c5d1ba772c7fd3336484cb21808f"
INVENTORY = "79c3d6e5162fb855e2349c63f903046b668bead1b2590125036c32a7dd19079e"
MODULE = "workbench.research.experiments.go2_teacher96_worker"
TOP = ROOT.parent
CSV = ROOT/"workbench/evidence/curated/planning/go2_wrench_map/teacher96_inventory.csv"
PILOT = (5,2,24,1,3,4,6,7,23,28,36,71)
REGISTRY = "registry.json"


def require(condition, why):
    if not condition:
        raise ValueError(why)


def read(p):
    return json.loads(p.read_bytes())


def panel(row):
    key = Path(row["relative_to_bound320"]).parents[4].name.removeprefix("jobs-")
    require(re.fullmatch(r"(pair1017[gh](?:floor|abrupt|load)|control1206[12]0b[01])",key),key)
    return key


def rows():
    require(digest(CSV) == INVENTORY,"wrong catalog")
    with CSV.open() as f:
        return list(csv.DictReader(f))


def register(base, out):
    pins = {}
    for r in rows():
        root = base / Path(r["relative_to_bound320"]).parents[3]
        pins[panel(r)] = digest(root/"manifest.json")
    require(len(pins)==10,"missing public panel")
    out.mkdir(parents=True,exist_ok=True)
    write_json(out/REGISTRY,dict(panels=pins,inventory=INVENTORY,training=False,promote=False))


def original(key):
    root = TOP/("jobs-"+key)/"optimized"
    raw = root/"manifest.json"
    require(digest(raw) == read(ROOT/REGISTRY)["panels"][key],f"untrusted panel {key}")
    m = read(raw)
    require(m["complete"] and m["accepted"],"incomplete acquisition")
    return root,m


def capture_inputs():
    base = ROOT/"public"
    seen = set()
    for r in rows():
        rel = Path(r["relative_to_bound320"])
        if rel in seen:
            continue
        seen.add(rel)
        origin,_ = original(panel(r))
        source = origin/"work/trials/results"/rel.name
        require(digest(source)==r["sha256"] and not source.is_symlink(),"wrong public tape")
        target = base/rel
        if not target.exists():
            target.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(source,target)
        require(digest(target)==r["sha256"],"different staged tape")
    require(len(seen)==40 and len(inventory(base))==40,"unexpected public input")
    return base


class Installed(ComposeExecutor):
    def preflight(self,plan,run_dir):
        p = super().preflight(plan,run_dir)
        role = p["roles"]["sim"]
        require(p["gpu_uuid"]==GPU and p["install_uuid"]==INSTALL
                and role["image_id"]==IMAGE and role["service"]==SERVICE,"installed Sim changed")
        return p


def make_plan(name, ranks=None, *, refine=None, zero=False, transition=False, scale=False,
              handoff=False, loaded_restart=False, one_cycle=False, limited=False, front_transfer=False):
    if name in ("force","points"):
        inputs = dict(sim_source=str(ROOT/"payload/runtime/docker/sim/app"),
                      protocol_source=str(ROOT/"payload/runtime/common/protocol"),
                      tapes=str(capture_inputs()),catalog=str(CSV))
        argv = (name,"--base","{tapes}","--inventory","{catalog}",
                "--out","{run}/trials","--ranks",ranks)
    else:
        origin, m = original(name)
        src = TOP/name
        inputs = dict(sim_source=str(src/"payload/runtime/docker/sim/app"),
                      protocol_source=str(src/"payload/runtime/common/protocol"),
                      model=str(src/"payload/data/models/assemblies/zed-mini"),
                      arm_camera=str(src/"payload/data/calibration/cameras/zed_mini.hand_eye.json"),
                      sim_yaml=str(src/"payload/config/sim/config.yaml"),
                      research=str(src/"workbench/research/experiments"),
                      engine=str(TOP/"engine-input"),cases=str(src/"plans/d2.json"))
        for k in m["inputs"]:
            if re.fullmatch("dr22610[12](_v10)?",k):
                branch = k[:8]
                inputs[k] = str(TOP/f"jobs-brake780-{branch}/optimized/work/trials/results/{branch}-v10.npz")
        require(set(m["inputs"])==set(inputs),"unexpected extra inputs")
        for k,path in inputs.items():
            require(inventory(Path(path))==m["inputs"][k],f"source drift {name}/{k}")
        if name.startswith("pair1017"):
            # Only the loader changes for the new Sim. The resulting engine
            # manifest must equal the original. Do not edit any donor file.
            code = ROOT/"compat"/name
            loader = "go2_gen2_engine.py"
            replace = TOP/"control120610b0/workbench/research/experiments"/loader
            require(digest(replace)==LOADER,"wrong engine loader")
            if not code.exists():
                shutil.copytree(inputs["research"],code)
                shutil.copyfile(replace,code/loader)
            expected = dict(m["inputs"]["research"])
            expected[loader] = inventory(replace)["."]
            require(inventory(code)==expected,"different public code")
            inputs["research"] = str(code)
        require(digest(origin/"work/trials/engine.json")==ENGINE,"wrong source engine")
        argv = ("replay","--model","{model}","--source","{research}","--config","{sim_yaml}",
                "--plan","{cases}","--output","{run}/trials","--engine","{engine}")
    module = MODULE
    if name not in ("force","points") and ranks:
        selected = set(map(int,ranks.split(",")))
        require(selected and selected<={int(r["rank"]) for r in rows() if panel(r)==name},
                "rank not in panel")
        inputs.update(solver_source=str(ROOT/"payload/runtime/docker/sim/app"),
                      tapes=str(capture_inputs()),catalog=str(CSV))
        argv = (*argv[1:],"--base","{tapes}","--inventory","{catalog}",
                "--solver-source","{solver_source}","--ranks",ranks)
        module = "workbench.research.experiments.go2_teacher96_live"
    if scale:
        require(not (refine or zero or transition) and ranks in ("24","36"),"wrong scaling probe")
        anchor=TOP/"wrench96-1262/results/refine-high"
        attempt=read(anchor/"result.json")["attempt"]
        require(re.fullmatch(r"try-[0-9]+",attempt),"unknown attempt")
        inputs["scale"]=str(anchor/attempt/"work/trials/receipt.json")
        argv=(*argv,"--scale","{scale}")
    if transition:
        require(not zero and not refine and ranks and set(map(int,ranks.split(",")))<={2,3,24,36},
                "wrong transition study")
        argv=(*argv,"--transition")
    if handoff:
        require(ranks and not (zero or scale or refine) and name not in ("force", "points"),
                "handoff is a live diagnostic only")
        argv=(*argv,"--handoff")
    if limited:
        require(handoff, "limited MPPI requires handoff")
        argv=(*argv,"--limited")
    if front_transfer:
        argv=(*argv,"--front-transfer")
    if loaded_restart:
        require(handoff, "restart transfer requires handoff")
        argv=(*argv,"--loaded-restart")
    if one_cycle:
        require(loaded_restart, "cycle requires restart transfer")
        argv=(*argv,"--one-cycle")
    if zero:
        require(not refine and ranks in ("5","2","24"),"wrong zero check")
        argv=(*argv,"--zero")
    if refine:
        require(name=="control120620b0" and ranks=="24" and refine in ("action","low","high"),
                "wrong action refinement")
        module="workbench.research.experiments.go2_teacher96_refine"
        inputs.pop("solver_source")
        inputs["packet"]=str(ROOT/"rank-024.npz")
        argv=(*argv[:-4],"--packet","{packet}","--mode",refine)
    stage = Stage("probe",module,argv,role="sim",gpu=True,timeout_s=3600,inputs=tuple(inputs),
                  writes=("trials",),runtime_sources=("sim_source","protocol_source"))
    return Plan("teacher96","walking",dict(task=name,training=False,promote=False,
                scope="diagnostic collection"),inputs,{},[stage],"trials/receipt.json")


def differences(old, new, group):
    import numpy as np
    keys = ("rows","write","robust_feedback","robust_targets","robust_phase","arm_log",
            "held_samples","rl_index","rl_options","g2_support","gen2_reaction","source",
            "gen2_material","rl_sensors","g2_motion")
    result = {}
    with np.load(old,allow_pickle=False) as a, np.load(new,allow_pickle=False) as b:
        require(str(a["case"])==str(b["case"]) and str(a["rl_checkpoint"])==str(b["rl_checkpoint"]),
                "case or actor mismatch")
        for k in keys:
            x,y = a[k], b[k]
            n = min(len(x),len(y))
            if x.shape[1:]!=y.shape[1:]:
                result[k] = dict(first=0,shape=[list(x.shape),list(y.shape)])
                continue
            mask = x[:n]!=y[:n]
            if x.dtype.kind=="f":
                mask &= ~(np.isnan(x[:n]) & np.isnan(y[:n]))
            diff = np.nonzero(mask)[0]
            if len(diff) or len(x)!=len(y):
                i = int(diff[0]) if len(diff) else n
                tick = int(a["held_ticks"][i]) if k in ("held_samples","g2_support") and i<len(a["held_ticks"]) else i
                if k=="rl_index":
                    tick *= 2
                if k=="rl_options":
                    tick = int(min(x[i,0] if i<len(x) else 1e9,y[i,0] if i<len(y) else 1e9))
                result[k] = dict(first=tick,shape=[list(x.shape),list(y.shape)])
                if x.dtype.kind=="f" and i<n:
                    result[k]["max_abs_first"] = float(np.max(np.abs(x[i]-y[i])))
    return dict(source=digest(old),copy=digest(new),different=result,
                same=not result, ranks=[int(r["rank"]) for r in group])


def report(name, target):
    result = verify(target)
    if not result["complete"] or not result["accepted"]:
        # Failed worker: verify() often reports only the missing *per-run*
        # receipt, whose unique path would defeat repeated fault detection.
        for log in sorted((target/"logs").glob("*")):
            if not log.is_file() or log.is_symlink():
                continue
            lines = log.read_text(errors="replace").splitlines()
            for line in reversed(lines):
                if re.match(r"^[A-Za-z_][.\w]*(Error|Exception):",line):
                    raise RuntimeError(re.sub("0x[0-9a-f]+","<pointer>",line)[:480])
    require(result["complete"] and result["accepted"] and result["executor"]["gpu_uuid"]==GPU,
            str(result.get("error","incomplete capture")))
    work = target/"work/trials"
    if name in ("force","points"):
        return read(work/"receipt.json")
    require(digest(work/"engine.json")==ENGINE,"wrong rehost engine")
    if {"refinement","oracle","zero","scale"}.intersection(read(work/"receipt.json")):
        return read(work/"receipt.json")
    origin, parent = original(name)
    files = defaultdict(list)
    for r in rows():
        if panel(r)==name:
            files[Path(r["relative_to_bound320"]).name].append(r)
    snapshots = []
    for filename,group in files.items():
        old = origin/"work/trials/results"/filename
        new = work/"results"/filename
        require(digest(old)==group[0]["sha256"] and digest(new)==read(work/"receipt.json")["files"][filename],
                "different tape hashes")
        snapshots.append(differences(old,new,group))
    return dict(original_gpu=parent["executor"]["gpu_uuid"],original_sim=parent["executor"]["roles"]["sim"]["image_id"],
                engine=ENGINE,checks=snapshots,training=False,promote=False)


def execute(name, key, ranks, *, refine=None):
    path = ROOT/"results"/key
    path.mkdir(parents=True,exist_ok=True)
    if (path/"result.json").exists():
        prior = read(path/"result.json")
        require(prior["job"]==name and prior["ranks"]==ranks and
                digest(path/prior["attempt"]/"manifest.json")==prior["manifest"],"different resume")
        require(report(name,path/prior["attempt"])==prior["evidence"],"resume evidence drift")
        return
    attempt = "try-"+str(time.time_ns())
    target = path/attempt
    start = time.time()
    status = dict(job=name,attempt=attempt,ranks=ranks,started=start,gpu=GPU)
    write_json(path/"active.json",status)
    print(datetime.now(timezone.utc).isoformat(),name,key,flush=True)
    try:
        require(shutil.disk_usage(ROOT).free > 8*2**30,"disk reserve")
        plan = make_plan(name,ranks,refine=refine,zero=key.startswith("zero-"),
                         front_transfer=key.startswith(("live-handoff-loaded-limited-front-","transition-handoff-loaded-limited-front-")),
                         limited=key.startswith(("live-handoff-loaded-limited-","transition-handoff-loaded-limited-")),
                         handoff=key.startswith(("live-handoff-","transition-handoff-")),
                         loaded_restart=key.startswith(("live-handoff-loaded-","transition-handoff-loaded-")),
                         one_cycle=key.startswith(("live-handoff-loaded-cycle-","transition-handoff-loaded-cycle-")),
                         transition=key.startswith("transition-"),scale=key.startswith("scale-"))
        dest = TOP.parent.parent
        run(plan,target,Installed(dest,"demo",gpu=GPU))
        evidence = report(name,target)
        write_json(path/"result.json",dict(status,finished=time.time(),evidence=evidence,
                   manifest=digest(target/"manifest.json")))
        print("verified collection",name,flush=True)
    except Exception as err:
        write_json(path/(attempt+"-error.json"),dict(status,error=str(err),finished=time.time()))
        traceback.print_exc()
        raise


def handoff_panels(live, tag, jobs, with_restarts):
    """Lease GPU1 once per batch. Sim containers and result trees are per panel."""
    pending = [(name, f"live-{tag}-{name}", ",".join(group)) for name, group in live.items()]
    if with_restarts:
        restart = [(name, f"transition-{tag}-{name}", rank)
                   for name, group in live.items() for rank in group if rank in ("24", "36")]
        require({r[2] for r in restart} == {"24", "36"}, "missing restart pair")
        pending = restart + pending
    failures = []
    with (TOP/"go2-gen2-gpu1.lock").open("r+") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        require(shutil.disk_usage(ROOT).free > (8+jobs)*2**30, "batch disk reserve")
        gpu = subprocess.check_output(["nvidia-smi","-i","1","--query-gpu=uuid",
                                       "--format=csv,noheader"],text=True).strip()
        require(gpu == GPU, "wrong GPU")
        # The public tapes are the only shared staging input. Each older
        # panel requiring a compatibility source tree appears only once.
        capture_inputs()
        with ThreadPoolExecutor(max_workers=jobs) as pool:
            futures = {pool.submit(execute, *task): task[1] for task in pending}
            for f in as_completed(futures):
                if f.exception() is not None:
                    failures.append(futures[f])
    if failures:
        raise SystemExit("incomplete acquisition: "+str(failures))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--register",type=Path)
    parser.add_argument("--out",type=Path)
    parser.add_argument("--panels",nargs="+")
    parser.add_argument("--force")
    parser.add_argument("--tag",default="pilot",
                        help="handoff for preview, handoff-loaded to wait for the new diagonal, "
                             "handoff-loaded-cycle to yield after it returns")
    parser.add_argument("--live")
    parser.add_argument("--zero",action="store_true",help="Use --live 5,2,24 for the zeroed student")
    parser.add_argument("--transition",action="store_true")
    parser.add_argument("--jobs",type=int,choices=(1,2,3),default=1)
    parser.add_argument("--with-restarts",action="store_true")
    parser.add_argument("--scale",action="store_true")
    parser.add_argument("--points",action="store_true")
    parser.add_argument("--refine",choices=["high","low","action"],nargs="+")
    args=parser.parse_args()
    if args.register:
        register(args.register,args.out)
        return
    require(TOP.name=="go2-gen2-v2-field413" and ROOT.name.startswith("wrench96-"),"wrong workspace")
    require(re.fullmatch("[a-z0-9-]{1,36}",args.tag),"unsafe tag")
    if args.tag.split("-")[0]=="handoff":
        require(args.live and not (args.scale or args.zero or args.refine), "live handoff only")
    if args.jobs > 1 or args.with_restarts:
        require(args.tag.split("-")[0]=="handoff" and not args.transition,
                "parallel runs require a handoff pilot")
    require(not args.zero or args.live,"--zero requires public live ranks")
    require(not args.transition or (args.live and not args.zero),"separate transition diagnostics")
    require(not args.scale or (args.live and not (args.zero or args.transition)),"separate scaling study")
    if args.refine:
        require(not any((args.force,args.live,args.panels,args.points)) and
                len(set(args.refine))==len(args.refine),"separate refinement queue required")
        failures=[]
        for mode in args.refine:
            with (TOP/"go2-gen2-gpu1.lock").open("r+") as handle:
                fcntl.flock(handle,fcntl.LOCK_EX)
                try:
                    gpu=subprocess.check_output(["nvidia-smi","-i","1","--query-gpu=uuid",
                                                 "--format=csv,noheader"],text=True).strip()
                    require(gpu==GPU,"wrong GPU")
                    execute("control120620b0","refine-"+mode,"24",refine=mode)
                except Exception:
                    failures.append(mode)
        if failures:
            raise SystemExit("incomplete refinement: "+str(failures))
        return
    require(not args.points or args.force,"--points requires --force ranks")
    require(sum(bool(x) for x in (args.panels,args.force,args.live))==1,"choose one lane")
    authorized = set(read(ROOT/REGISTRY)["panels"])
    live = defaultdict(list)
    if args.live:
        catalog = {int(r["rank"]):panel(r) for r in rows()}
        ranks = list(map(int,args.live.split(",")))
        require(len(set(ranks))==len(ranks) and set(ranks)<=set(PILOT),"development pilot only")
        require(not args.zero or set(ranks)<={5,2,24},"unexpected zero check")
        require(not args.transition or set(ranks)<={2,3,24,36},"unregistered transition check")
        require(not args.scale or set(ranks)<={24,36},"unregistered scale check")
        for rank in ranks:
            live[catalog[rank]].append(str(rank))
    elif args.panels:
        require(set(args.panels)<=authorized,"unknown panel")
    else:
        selected = list(map(int,args.force.split(",")))
        require(len(set(selected))==len(selected) and set(selected)<=set(range(1,97)),"wrong ranks")
    gpu = subprocess.check_output(["nvidia-smi","-i","1","--query-gpu=uuid","--format=csv,noheader"],
                                  text=True).strip()
    require(gpu==GPU,"wrong GPU")
    if args.jobs > 1 or args.with_restarts:
        handoff_panels(live, args.tag, args.jobs, args.with_restarts)
        return
    failures=[]
    for name in (args.panels or live or ["points" if args.points else "force"]):
        key = name if args.panels else (("live-"+args.tag+"-"+name) if live else name+"-"+args.tag)
        if args.zero:
            key = "zero-"+args.tag+"-"+name
        if args.transition:
            key = "transition-"+args.tag+"-"+name
        if args.scale:
            key = "scale-"+args.tag+"-"+name
        ranks = ",".join(live[name]) if live else args.force
        with (TOP/"go2-gen2-gpu1.lock").open("r+") as handle:
            fcntl.flock(handle,fcntl.LOCK_EX)
            try:
                execute(name,key,ranks)
            except Exception:
                failures.append(key)
        if failures and len(failures)>=2 and not (ROOT/"results"/key/"result.json").exists():
            # Identical infrastructure failures need intervention, unlike a motion failure.
            errors = [read(sorted((ROOT/"results"/n).glob("try-*-error.json"))[-1])["error"]
                      for n in failures[-2:]]
            if errors[0]==errors[1]:
                raise RuntimeError("shared runner error: "+errors[0])
    if failures:
        raise SystemExit("incomplete acquisition: "+str(failures))


if __name__=="__main__":
    main()
