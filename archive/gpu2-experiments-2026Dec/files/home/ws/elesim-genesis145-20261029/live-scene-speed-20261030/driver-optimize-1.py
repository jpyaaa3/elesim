from pathlib import Path
import json,shutil,subprocess,time,traceback
WORK=Path("/home/hckang/ws/elesim-genesis145-20261029")
TASK=WORK/"live-scene-speed-20261030"
source=(WORK/"production-driver.py").read_text()
prefix=source[:source.index("\ntry:\n    print('WAITING_FOR_PUBLISHED_IMAGE'")]
needle="pythonpath='/measure/pytest-site:/source:/opt/openrobots/lib/python3.10/site-packages'"
assert prefix.count(needle)==1
prefix=prefix.replace(needle,"pythonpath='/measurement-source/payload/runtime/docker/sim/app:/measurement-source/payload/runtime/common/protocol:/measure/pytest-site:/measurement-source:/source:/opt/openrobots/lib/python3.10/site-packages'")
prefix=prefix.replace("    flags=[]", "    flags=['--workdir','/measurement-source']")
exec(compile(prefix,str(WORK/"production-driver.py"),"exec"))
IMAGE="sha256:fe30fd0a76fd721f36ded1e5d26457cf132cf87f41913591bd27166832e910e6"
GPU="GPU-a40782b2-881c-e285-2a8e-66cae9162a01"
RESULT={"complete":False,"image":IMAGE,"gpu":GPU,"containers":[],"stages":[]}
def save(name,value):
    (TASK/name).write_text(json.dumps(value,indent=2,allow_nan=False)+"\n")
def inventory():
    ids=subprocess.check_output(DOCKER+["ps","-aq","--no-trunc"],text=True).split()
    rows=json.loads(subprocess.check_output(DOCKER+["inspect",*ids],text=True))
    return {row["Id"]:{"name":row["Name"],"image":row["Image"],"status":row["State"]["Status"]} for row in rows}
before=inventory()
save("containers-before.json",before)
def preservation():
    after=inventory()
    return {"count":len(before),"missing":sorted(set(before)-set(after)),"changed":[k for k in before if k in after and before[k]!=after[k]]}
try:
    PLAN["mounts"] += [{"type":"bind","source":str(TASK/"source"),"target":"/measurement-source","read_only":True},
        {"type":"bind","source":PLAN["checkout"]+"/payload/data","target":"/measurement-source/payload/data","read_only":True}]
    lines=Path(PLAN["measure"][-1]).read_text().splitlines()
    text="\n".join(lines).replace(PLAN["gpu"],GPU)
    lines=text.splitlines()
    assert sum(line.startswith("    volumes:") for line in lines)==1
    lines=["    volumes: !override "+json.dumps(PLAN["mounts"]) if line.startswith("    volumes:") else line for line in lines]
    template=TASK/"gpu2.compose.yaml"
    template.write_text("\n".join(lines)+"\n")
    PLAN["measure"]=[*PLAN["measure"][:-1],str(template)]
    PLAN["gpu"]=GPU
    for stage,argv in [["tests",["python3","-m","pytest","-q","-p","pytest_subtests.plugin","-p","no:cacheprovider","/measurement-source/workbench/tests/apps/sim","--ignore=/measurement-source/workbench/tests/apps/sim/rl"]],["gpu1",["python3","-m","workbench.research.support.worker","--metadata","/measure/live-scene-speed-20261030/optimize-1/metadata.json","--module","workbench.research.debug.probe_scene_rebuild","--role","sim","--simulation-config","/opt/elesim/config/app.installed.yaml","--","/opt/elesim/config/app.installed.yaml","/opt/elesim/data/models/assemblies/zed-mini","--output","/measure/live-scene-speed-20261030/optimize-1/result.json"]],["gpu2",["python3","-m","workbench.research.support.worker","--metadata","/measure/live-scene-speed-20261030/optimize-2/metadata.json","--module","workbench.research.debug.probe_scene_rebuild","--role","sim","--simulation-config","/opt/elesim/config/app.installed.yaml","--","/opt/elesim/config/app.installed.yaml","/opt/elesim/data/models/assemblies/zed-mini","--output","/measure/live-scene-speed-20261030/optimize-2/result.json","--variant","1"]]]:
        name="scene-speed-o1-"+stage
        cache=WORK/"cache"/name
        assert not cache.exists()
        shutil.copytree(WORK/"cache"/"objgpu2-small-obj",cache)
        code,wall,text=launch(name,argv,cache,IMAGE,fresh=False)
        RESULT["stages"].append({"name":stage,"exit":code,"wall_s":wall,"tail":text.splitlines()[-45:]})
        save("progress.json",RESULT)
        if code:raise RuntimeError(stage+" failed; all diagnostics retained")
    RESULT["complete"]=True
except BaseException as exc:
    RESULT["error"]=str(exc)
    traceback.print_exc()
finally:
    RESULT["preservation"]=preservation()
    save("result.json",RESULT)
    print("FINAL",json.dumps({k:RESULT.get(k) for k in ("complete","error","preservation")}),flush=True)
