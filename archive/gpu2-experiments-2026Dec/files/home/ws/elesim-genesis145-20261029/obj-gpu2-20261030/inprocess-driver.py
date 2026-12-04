from pathlib import Path
import hashlib,json,shutil,subprocess,time,traceback
WORK=Path("/home/hckang/ws/elesim-genesis145-20261029")
TASK=WORK/"obj-gpu2-20261030"
deadline=time.monotonic()+1800
print("WAITING_FOR_FULL_RECONSTRUCTION_TRIALS",flush=True)
while True:
    text=(TASK/"driver-v2.log").read_text(errors="replace")
    if any(line.startswith("FINAL ") for line in text.splitlines()):
        finished=json.loads((TASK/"result.json").read_text())
        assert finished["complete"],finished.get("error")
        break
    if time.monotonic()>deadline:raise TimeoutError("preceding trials not finished")
    time.sleep(2)
source=(WORK/"production-driver.py").read_text()
prefix=source[:source.index("\ntry:\n    print('WAITING_FOR_PUBLISHED_IMAGE'")]
exec(compile(prefix,str(WORK/"production-driver.py"),"exec"))
PLAN["gpu"]="GPU-a40782b2-881c-e285-2a8e-66cae9162a01"
PLAN["measure"]=[*PLAN["measure"][:-1],str(TASK/"gpu2.compose.yaml")]
RESULT={"containers":[]}
def save(name,value):
    (TASK/"inprocess-container-progress.json").write_text(json.dumps(value,indent=2)+"\n")
cache=WORK/"cache"/"objgpu2-inprocess"
assert not cache.exists()
shutil.copytree(WORK/"cache"/"objgpu2-baseline",cache)
image="sha256:fe30fd0a76fd721f36ded1e5d26457cf132cf87f41913591bd27166832e910e6"
try:
    code,wall,text=launch("objgpu2-inprocess",["python3","/measure/obj-gpu2-20261030/inprocess.py"],cache,image,fresh=False)
    result={"exit_code":code,"container_wall_s":wall,"containers":RESULT["containers"]}
    (TASK/"inprocess-container-result.json").write_text(json.dumps(result,indent=2)+"\n")
    print("INPROCESS_DONE",code,wall,flush=True)
except BaseException:
    traceback.print_exc()
    raise
