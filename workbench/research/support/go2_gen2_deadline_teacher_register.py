"""Freeze the public teacher comparison and generate idempotent GPU1 submissions."""
from argparse import ArgumentParser
from pathlib import Path
import shutil
import subprocess
import sys

from . import go2_gen2_deadline_teacher_dispatch as d

TAGS = ("1g0","1h0","2g0","2h0","1g1","1h1","2g1","2h1")
PRIOR = "e546e607b4af3bbfae74e2a2c9a5b7e79c22c71170210fdbdd2db3a391c5ce0f"
ENV = "01ddc8db5918e8ba1f903d5bb654d6ba6f1d478cd776fceb12a5bc8190b1bf39"
LANE = "3f0a78c8458b99529a6d729f2d6d22ec291f990e509118dd69a0fb8bcc86fe04"


def marks(root, files, filename):
    with (root/filename).open("x") as stream:
        for path in sorted(files):
            stream.write(f"{d.pin(root/path)}  {path}\n")
    return d.pin(root/filename)


def check(base, stage):
    for seed in d.PINS:
        root=stage/f"dr{seed}"
        data=d.metadata(root,d.spec(str(seed-226100)+"g0"))
        d.require({str(p.relative_to(root)):d.pin(p) for p in root.rglob("*")
                   if p.is_file() and p!=root/"meta.json"}==data["files"],"different source bundle")
    before=base/"v2-frozen1233/stage.sha256"
    d.require(d.pin(before)==PRIOR, "different parent")
    checkout=Path(__file__).resolve().parents[3]
    files={k:v for v,k in (s.split() for s in before.read_text().splitlines())}
    for folder in ("analysis","support","experiments"):
        source=checkout/"workbench/research"/folder
        for path in source.glob("go2_gen2*teacher*.py"):
            files[str(path.relative_to(checkout))]=d.pin(path)
    d.require(all(k in files for k in ("workbench/research/analysis/go2_gen2_deadline_teacher_result.py",
                    d.SUPPORT+"/go2_gen2_deadline_teacher_bench.py")), "missing teacher driver")
    for k,v in sorted(files.items()):
        d.require(d.pin(checkout/k)==v, "different validation source "+k)
        target=stage/k
        target.parent.mkdir(parents=True,exist_ok=True)
        if not target.exists():
            shutil.copyfile(checkout/k,target)
        d.require(d.pin(target)==v,"changed staged source "+k)
    manifest=[str(p.relative_to(stage)) for p in stage.rglob("*") if p.is_file()]
    d.require(len(manifest)==len(files)+2156,"unexpected staged sources")
    return marks(stage,manifest,"stage.sha256")


def launcher(stage):
    return f"""set -euo pipefail
test "$(sha256sum ../v2-plant738/env.sh | cut -c1-64)" = {ENV}
source ../v2-plant738/env.sh
sha256sum --quiet -c files.sha256
stage="$base/v2-scholar{d.STUDY}"
(cd "$stage"; test "$(sha256sum stage.sha256|cut -c1-64)" = {stage}; sha256sum --quiet -c stage.sha256)
test "$GO2_BOARD" = 1
test "$GO2_UUID" = {d.GPU}
if [ "${{1:-}}" != --dry ];then
 test ! -e run.rc
 trap 'echo $? >"$kit/run.rc"' EXIT
 exec 8>>"$top/go2-gen2-gpu1.lock"
 flock -n 8
 test "$(nvidia-smi -i "$GO2_UUID" --query-gpu=memory.free --format=csv,noheader,nounits)" -gt 19500
fi
cd "$stage"
export PYTHONPATH=".:dr226101/common/payload/runtime/docker/sim/app:dr226101/common/payload/runtime/common/protocol"
"$py" -Bu -m workbench.research.support.go2_gen2_deadline_teacher_dispatch "$kit" "$@"
cd "$kit"
if [ "${{1:-}}" != --dry ];then sha256sum --quiet -c review.ok;fi
"""


def freeze(base):
    stage=base/f"v2-scholar{d.STUDY}"
    stamp=check(base,stage)
    grants=[]
    for i,tag in enumerate(TAGS):
        request=d.spec(tag)
        kit=base/request["kit"]
        kit.mkdir()
        d.store(kit/"request.json",request)
        (kit/"run.sh").write_text(launcher(stamp))
        pin=marks(kit,["run.sh","request.json"],"files.sha256")
        grants.append(dict(kit=kit.name,pin=pin,trials=sorted(request["tasks"]),priority=189+i,
                           require=[request["require"]],gpu=1,uuid=d.GPU,gib=12,
                           seconds=5300 if tag[-1]=="1" else 2800))
    register=base/f"v2-public{d.STUDY}"
    register.mkdir()
    d.store(register/"queue.json",dict(stage=stamp,requests=grants,train=False,promote=False))
    print(stamp,d.pin(register/"queue.json"),flush=True)


def admit(base, stamp, pin):
    """Only submit absent jobs. Existing failures are never resubmitted."""
    stage=base/f"v2-scholar{d.STUDY}"
    queue=base/f"v2-public{d.STUDY}"/"queue.json"
    lane=base/"v2-deadline968"
    d.require(d.pin(lane/"stage.sha256")==LANE and d.pin(queue)==pin
              and d.pin(stage/"stage.sha256")==stamp and d.read(queue)["stage"]==stamp,
              "different scheduler or study")
    for folder in (lane,stage):
        subprocess.run(["sha256sum","--quiet","-c","stage.sha256"],check=True,cwd=folder)
    supervisor=lane/d.SUPPORT/"go2_gen2_deadline_supervisor.py"
    for tag,item in zip(TAGS,d.read(queue)["requests"],strict=True):
        req=d.spec(tag)
        kit=base/item["kit"]
        d.require(req["kit"]==kit.name and req==d.read(kit/"request.json") and
                  d.pin(kit/"files.sha256")==item["pin"] and item["trials"]==sorted(req["tasks"])
                  and item["gpu"]==1 and item["uuid"]==d.GPU and item["require"]==[req["require"]],
                  "registration differs from trial")
        job=lane/kit.name/"job.json"
        if not job.exists():
            subprocess.run([sys.executable,"-B",str(supervisor),str(lane),"register",kit.name,
                            item["pin"],"--seconds",str(item["seconds"]),"--gib",str(item["gib"]),
                            "--priority",str(item["priority"]),"--gpu","1","--require",*item["require"],
                            "--trials",*item["trials"]],check=True)
        actual=d.read(job)
        d.require({k:v for k,v in actual.items() if k!="registered"}==item,"different active job")


if __name__=="__main__":
    cli=ArgumentParser()
    cli.add_argument("base",type=Path)
    cli.add_argument("--admit",nargs=2)
    args=cli.parse_args()
    if args.admit:
        admit(args.base.resolve(),*args.admit)
    else:
        freeze(args.base.resolve())
