from pathlib import Path
import hashlib, json, math, re, shutil, subprocess, time, traceback

WORK=Path("/home/hckang/ws/elesim-genesis145-20261029")
TASK=WORK/"obj-gpu2-20261030"
source=(WORK/"production-driver.py").read_text()
prefix=source[:source.index("\ntry:\n    print('WAITING_FOR_PUBLISHED_IMAGE'")]
exec(compile(prefix,str(WORK/"production-driver.py"),"exec"))
GPU="GPU-a40782b2-881c-e285-2a8e-66cae9162a01"
IMAGE="sha256:fe30fd0a76fd721f36ded1e5d26457cf132cf87f41913591bd27166832e910e6"
RESULT={"complete":False,"gpu":GPU,"image":IMAGE,"scope":"cached production scene reconstructed in new processes with one new fixed collision OBJ and both camera replicas; no DDS or WebRTC","runs":[],"containers":[]}
def save(name,value):
    path=TASK/name
    part=path.with_suffix(path.suffix+".partial")
    part.write_text(json.dumps(value,indent=2,allow_nan=False)+"\n")
    part.replace(path)
def inventory():
    identities=subprocess.check_output(DOCKER+["ps","-aq","--no-trunc"],text=True).split()
    values=json.loads(subprocess.check_output(DOCKER+["inspect",*identities],text=True))
    return {v["Id"]:{"image":v["Image"],"name":v["Name"],"status":v["State"]["Status"]} for v in values}
BEFORE=inventory()
save("containers-before.json",BEFORE)
def preservation():
    after=inventory()
    missing=sorted(set(BEFORE)-set(after))
    changed=[key for key in BEFORE if key in after and BEFORE[key]!=after[key]]
    return {"baseline_count":len(BEFORE),"missing":missing,"changed":changed,"all_preserved":not missing and not changed}
def digest_tree(root):
    digest=hashlib.sha256()
    for path in sorted(root.rglob("*")):
        if path.is_file():
            digest.update(str(path.relative_to(root)).encode())
            digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()
def mesh_case(name, subdivisions):
    phi=(1+math.sqrt(5))/2
    vertices=[(-1,phi,0),(1,phi,0),(-1,-phi,0),(1,-phi,0),(0,-1,phi),(0,1,phi),(0,-1,-phi),(0,1,-phi),(phi,0,-1),(phi,0,1),(-phi,0,-1),(-phi,0,1)]
    def norm(v):
        scale=math.sqrt(sum(x*x for x in v))
        return tuple(x/scale for x in v)
    vertices=[norm(v) for v in vertices]
    faces=[(0,11,5),(0,5,1),(0,1,7),(0,7,10),(0,10,11),(1,5,9),(5,11,4),(11,10,2),(10,7,6),(7,1,8),(3,9,4),(3,4,2),(3,2,6),(3,6,8),(3,8,9),(4,9,5),(2,4,11),(6,2,10),(8,6,7),(9,8,1)]
    for _ in range(subdivisions):
        edges={}
        def mid(a,b):
            key=tuple(sorted((a,b)))
            if key not in edges:
                edges[key]=len(vertices)
                vertices.append(norm(tuple((vertices[a][i]+vertices[b][i])/2 for i in range(3))))
            return edges[key]
        next_faces=[]
        for a,b,c in faces:
            ab,bc,ca=mid(a,b),mid(b,c),mid(c,a)
            next_faces.extend(((a,ab,ca),(b,bc,ab),(c,ca,bc),(ab,bc,ca)))
        faces=next_faces
    transformed=[]
    for x,y,z in vertices:
        radius=.12*(1+.08*math.sin(7*x)*math.cos(5*z)+.04*math.sin(9*y))
        transformed.append((1.1+radius*x,.35+radius*y,.3+radius*z))
    folder=TASK/name
    folder.mkdir()
    mesh=folder/"object-1.obj"
    text="".join("v %.9f %.9f %.9f\n"%v for v in transformed)
    text+="".join("f %d %d %d\n"%(a+1,b+1,c+1) for a,b,c in faces)
    mesh.write_text(text)
    sha=hashlib.sha256(mesh.read_bytes()).hexdigest()
    manifest=folder/"scene.json"
    manifest.write_text(json.dumps({"schema_version":1,"scene_id":name,"frame_id":"world","units":"m","provenance":{"source":"synthetic deformed icosphere for cached OBJ rebuild timing"},"objects":[{"object_id":"object-1","label":"timing-object","role":"obstacle","mesh_file":mesh.name,"sha256":sha,"observed_points":len(vertices),"predicted_points":0}]},sort_keys=True)+"\n")
    return {"name":name,"vertices":len(vertices),"faces":len(faces),"mesh_bytes":mesh.stat().st_size,"mesh_sha256":sha,"manifest":str(manifest),"revision":hashlib.sha256(manifest.read_bytes()).hexdigest(),"fixed":True,"collision":True,"convexify":False,"decimate":False}
def run(name,cache,case=None):
    inside="/measure/obj-gpu2-20261030"
    argv=["python3","-m","workbench.research.support.worker","--metadata",inside+"/"+name+"-metadata.json","--module","workbench.research.debug.profile_sim_walking","--role","sim","--simulation-config","/opt/elesim/config/app.installed.yaml","--","/opt/elesim/config/app.installed.yaml","/opt/elesim/data/models/assemblies/zed-mini","--command","0","0","0","--duration",".5","--settle","2","--stop","2","--repeat","1","--cycles","1","--cameras","--keep-target","--output",inside+"/"+name+".jsonl"]
    if case:
        argv+=["--scene-manifest",inside+"/"+case["name"]+"/scene.json"]
    gpu_before=subprocess.check_output(["nvidia-smi","--query-gpu=index,uuid,memory.used,utilization.gpu","--format=csv,noheader"],text=True)
    code,wall,text=launch(name,argv,cache,IMAGE,fresh=False)
    clean=re.sub(r"\x1b\[[0-?]*[ -/]*[@-~]","",text)
    physics=re.findall(r"\[runtime\] scene built in ([0-9.]+)s",clean)
    cameras=re.findall(r"\[sim-camera-worker\] (.+?) scene built in ([0-9.]+)s",clean)
    path=TASK/(name+".jsonl")
    records=[json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
    config=next((row for row in records if row.get("kind")=="configuration"),None)
    summary=next((row for row in records if row.get("kind")=="summary"),None)
    row={"name":name,"exit_code":code,"container_wall_s":wall,"physics_build_s":float(physics[0]) if physics else None,"camera_build_s":{key:float(value) for key,value in cameras},"configuration":config,"completed":summary.get("completed",False) if summary else False,"gpu_before":gpu_before,"mesh_case":case["name"] if case else None,"cache":str(cache)}
    RESULT["runs"].append(row)
    save("progress.json",RESULT)
    assert code==0 and row["completed"] and config,name+" failed; raw log and container retained"
    assert config["scene_object_count"]==(1 if case else 0)
    if case: assert config["scene_revision"]==case["revision"]
    print("MEASURED",json.dumps({key:row[key] for key in ("name","physics_build_s","camera_build_s","completed")}),"startup",config["startup_wall_s"],"obj_import",config["physics_scene_import_wall_s"],flush=True)

original_cache=WORK/"cache"/"final-cold145-1"
original_digest=digest_tree(original_cache)
try:
    assert shutil.disk_usage(ROOT).free>5*1024**3
    assert subprocess.check_output(DOCKER+["info","--format","{{.ID}}"],text=True).strip()=="2ee9c1c8-0d97-43a9-82eb-dfef7cda0ae3"
    template=Path(PLAN["measure"][-1]).read_text()
    assert template.count(PLAN["gpu"])==2
    template=template.replace(PLAN["gpu"],GPU)
    template_path=TASK/"gpu2.compose.yaml"
    template_path.write_text(template)
    PLAN["measure"]=[*PLAN["measure"][:-1],str(template_path)]
    PLAN["gpu"]=GPU
    RESULT["cases"]=[mesh_case("small-obj",2),mesh_case("medium-obj",5)]
    save("progress.json",RESULT)
    cache=WORK/"cache"/"objgpu2-baseline"
    assert not cache.exists()
    shutil.copytree(original_cache,cache)
    run("objgpu2-baseline",cache)
    for case in RESULT["cases"]:
        target=WORK/"cache"/("objgpu2-"+case["name"])
        assert not target.exists()
        shutil.copytree(cache,target)
        run("objgpu2-"+case["name"]+"-first",target,case)
        run("objgpu2-"+case["name"]+"-repeat",target,case)
    RESULT["complete"]=True
except BaseException as exc:
    RESULT["error"]=str(exc)
    traceback.print_exc()
finally:
    RESULT["original_cache_unchanged"]=digest_tree(original_cache)==original_digest
    RESULT["preservation"]=preservation()
    save("result.json",RESULT)
    print("FINAL",json.dumps({key:RESULT.get(key) for key in ("complete","error","original_cache_unchanged","preservation")}),flush=True)
