"""GPU1 public rail path crossover. Reuse the signed 1235 plant, not its outcomes."""
from argparse import ArgumentParser
import fcntl
import os
from pathlib import Path
import shutil
import subprocess

PARENT = "152f08f2ce2261ba8a2b6ac26fb9d2227473eeee22cc2aab3e15dc92ff3373c6"
BENCH = "go2_gen2_deadline_teacher_bench.py"


def freeze(base):
    from . import go2_gen2_deadline_rail_crossover as rail
    from . import go2_gen2_deadline_teacher_bench as bench
    from . import go2_gen2_deadline_teacher_register as register
    from . import go2_gen2_deadline_teacher_dispatch as d
    d.require(d.pin(base/"v2-scholar1235/stage.sha256")==PARENT,"different 1235 plant")
    for seed,data in rail.prepare(base).items():
        kit=base/f"v2-rail1236{seed-226100}"
        kit.mkdir()
        d.store(kit/"panel.json",data["panel"])
        (kit/d.TARGET).write_bytes(data["worker"])
        d.require(d.pin(kit/"panel.json")==bench.RAIL[seed],"different student plans")
        shutil.copyfile(bench.__file__,kit/BENCH)
        shutil.copyfile(__file__,kit/"rail_capture.py")
        launch=register.launcher(PARENT)
        line='"$py" -Bu -m workbench.research.support.go2_gen2_deadline_teacher_dispatch'
        d.require(launch.count(line)==1,"unknown launcher")
        (kit/"run.sh").write_text(launch.replace(line,'"$py" -Bu "$kit/rail_capture.py"'))
        stamp=register.marks(kit,[d.TARGET,BENCH,"rail_capture.py","run.sh","panel.json"],"files.sha256")
        print(kit.name,stamp)


def execute(kit,dry):
    from workbench.research.support import go2_gen2_deadline_teacher_dispatch as d
    from workbench.research.analysis import go2_gen2_deadline_teacher_result as result
    base=kit.parent
    top=base.with_name("go2-gen2-v2-field413")
    sid=kit.name[-1]
    seed=226100+int(sid)
    name=f"teacher1236{sid}d2h"
    root=base/"v2-scholar1235"/f"dr{seed}"
    d.require(kit.name==f"v2-rail1236{sid}" and sid in "12" and Path.cwd()==root.parent
              and d.pin(root.parent/"stage.sha256")==PARENT,"different public stage")
    meta=d.metadata(root,d.spec(sid+"h0"))
    d.require(d.pin(top/meta["checkpoint"])==meta["actor"],"different student")
    plan="plans/d2h.json"
    for src,rel in ((plan,"panel.json"),("d2/"+d.TARGET,d.TARGET)):
        meta["files"][src]=d.pin(kit/rel)
    entries,stamp=d.layout(meta,plan)
    folder=top/name
    run=top/("jobs-"+name)
    d.require(not run.exists() and not run.is_symlink(),"never repeat a capture")
    if not dry:
        job=d.read(base/"v2-deadline968"/kit.name/"job.json")
        d.require(job["trials"]==[name] and job["gpu"]==1 and job["uuid"]==d.GPU
                  and job["pin"]==d.pin(kit/"files.sha256") and job["require"]==["v2-teacher1235"+sid+"h0"]
                  and os.path.samefile(8,top/"go2-gen2-gpu1.lock"),"not registered on GPU1")
        fcntl.flock(8,fcntl.LOCK_EX|fcntl.LOCK_NB)
    folder.mkdir()
    for dst,src in entries.items():
        path={plan:kit/"panel.json","d2/"+d.TARGET:kit/d.TARGET}.get(src,root/src)
        target=folder/dst
        d.require(not Path(dst).is_absolute() and ".." not in Path(dst).parts and
                  d.pin(path)==meta["files"][src],"different source")
        target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(path,target)
    cmd=d.arguments(root.parent,stamp,meta["files"][plan])
    cmd[2]=str(kit/BENCH)
    env=dict(os.environ,PYTHONPATH=".:payload/runtime/docker/sim/app:payload/runtime/common/protocol")
    subprocess.run(cmd+(["--dry"] if dry else []),cwd=folder,env=env,check=True,pass_fds=() if dry else (8,))
    if not dry:
        rows=d.read(kit/"panel.json")
        names={row["name"]+".npz" for row in rows}
        d.require(len(names)==4,"incomplete public panel")
        _,proof=result._capture(top,meta,name,plan,rows[0]["name"],names)
        d.store(kit/"collection.json",dict(receipt=proof,training=False,promote=False))
        work=run/"optimized/work/trials"
        files=[kit/"files.sha256",kit/"collection.json",run/"state.json",run/"optimized/manifest.json",
               work/"receipt.json",work/"engine.json",work/"engine-audit.json",
               *sorted((work/"results").glob("*.npz"))]
        with (kit/"review.ok").open("x") as f:
            for p in files:
                f.write(f"{d.pin(p)}  {p}\n")
    nodes=list(folder.rglob("*"))
    d.require(all(not p.is_symlink() for p in nodes) and
              {str(p.relative_to(folder)):d.pin(p) for p in nodes if p.is_file()}==
              {dst:meta["files"][src] for dst,src in entries.items()},"unexpected staging files")
    shutil.rmtree(folder)


if __name__=="__main__":
    cli=ArgumentParser()
    cli.add_argument("path",type=Path)
    cli.add_argument("--dry",action="store_true")
    cli.add_argument("--freeze",action="store_true")
    args=cli.parse_args()
    if args.freeze:
        freeze(args.path.resolve())
    else:
        execute(args.path.resolve(),args.dry)
