"""One leased GPU1 public teacher acquisition in an isolated 1206 work tree."""
from argparse import ArgumentParser
import fcntl
from hashlib import sha256
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import threading
import time
import zipfile


TRIAL = re.compile(r"teacher123[4-9]([12])(?:a([gh])([0-3])|d2([gh]))")
REHOST = "05643d56c4020a65867d4f782bb18ca826c4e843c1351acd9018b043afcc7577"
ENGINE_AUDIT = "9bc5b980d7e3de02a67450eaa576753092c5806d7e4614e753ebc0e1808f602b"
LOADER = "b8b89f078ac587ed1f18a061c8a3bf523208c5d1ba772c7fd3336484cb21808f"
COMPOSE = "3d471ec0f4584893134468e53793a6037d26a0cbe202881828df256b5265f51e"
RESEARCH = "workbench/research/experiments"
CONTAINER_RESEARCH = "/bench/source/"+RESEARCH
TEACHER = "workbench.research.experiments.go2_gen2_teacher_run"
CLOCK = "4ef3368cf59fc6e9eb86928cfcb964e3bf416f3623a6864f233e175bb4e3bbb2"
V10 = {226101: "869d13bebb8029922a4a81fbd08d0cedcf1e8f3d237946eba020779a3a843114",
       226102: "8c04c40d39db0949c299b011f346579bba47b7909da503226fed0518f79aa408"}
DRIVES = ("WQ-AE", "AQ-WE", "WQ-SE", "AQ-DE")
RAIL = {226101: "b4e35ad246ba9beb1ffe9584fa9d2abc3318eb31269446c3196ace6925ee105e",
        226102: "6e2744744e2af0f6992630235e13d578a688b2f19893085676d8c61962407b4d"}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def pin(path):
    require(path.is_file() and not path.is_symlink(), "missing or indirect input")
    return sha256(path.read_bytes()).hexdigest()


def source_pin(root):
    files = {}
    for path in root.rglob("*"):
        require(not path.is_symlink(), "indirect restored path")
        name = path.relative_to(root).as_posix()
        if path.is_file() and not name.startswith("plans/"):
            files[name] = pin(path)
    return sha256(json.dumps(files, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _load(root, path):
    require(path.is_absolute() and pin(path) == REHOST, "different installed Sim admission")
    sys.path.insert(0, str(root))
    spec = importlib.util.spec_from_file_location("teacher_rehost", path)
    host = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(host)
    require(host.ROOT == root == host.dispatch.ROOT and TRIAL.fullmatch(root.name),
            "wrong restored work tree")
    # A private instance of the frozen executor admits exactly this teacher
    # directory. Its installation, Compose service and image checks stay intact.
    host.TRIAL = re.compile(re.escape(root.name))
    return host


def _inputs(host, data):
    root = host.ROOT
    match = TRIAL.fullmatch(root.name)
    require(match, "unregistered teacher directory")
    seed = 226100 + int(match[1])
    mode = (match[2] or match[4]).upper()
    names = [f"teacher-{mode}-{drive}" for drive in DRIVES]
    group = "teacher"
    if root.name.startswith("teacher1236"):
        require(match[4]=="h" and pin(root/"plans/d2.json")==RAIL[seed],
                "different public rail panel")
        group = "rail"
        names = ["rail-"+k for k in ("WQ-WE-AE","WQ-AQ-AE","AQ-WE-WE","AQ-WQ-WE")]
    if match[2]:
        name = names[int(match[3])]
        require(isinstance(data, dict) and set(data) == {"row", "manifest", "check", "seed"}
                and data["seed"] == seed and data["manifest"]["sha256"] == CLOCK
                and data["check"]["seed"] == seed and data["check"]["name"] == f"{name}--A-{seed}"
                and data["row"]["name"] == name and "robust" not in data["row"]
                and data["check"]["scene"] == data["row"]["scene"], "different teacher clock")
        rows, parents = [data["row"]], {}
        module = "go2_gen2_teacher_run"
        outputs = [data["check"]["name"]]
    else:
        outputs = ["actor-"+name for name in names]
        require(isinstance(data, list) and [r["name"] for r in data] == outputs, "wrong student panel")
        actor = root.parent/f"jobs-brake780-dr{seed}/optimized/work/trials/results/dr{seed}-v10.npz"
        require(actor.resolve() == actor and pin(actor) == V10[seed]
                and all(r["robust"]["path"] == str(actor) and r["robust"]["sha256"] == V10[seed]
                        for r in data), "different student actor")
        rows, parents = data, {f"dr{seed}_v10": str(actor)}
        module = "go2_gen2_run"
    require(all(row["split"] == "screen" and row["deadline_trial"]["training_only"] is True
                and row["deadline_trial"]["group"] == group and "train_block" not in row
                and row["deadline_trial"]["promote"] is False for row in rows),
            "not a public training-only comparison")
    return module, parents, outputs


def plan_for(host, cases):
    root = host.ROOT
    path = root/"plans/d2.json"
    require(pin(path) == cases, "different registered plan")
    data = host.read(path)
    module, parents, names = _inputs(host, data)
    inputs = {k: str((root/v).resolve()) for k,v in host.dispatch.PATHS.items()} | parents
    require(Path(inputs["engine"]) == root.parent/"engine-input"
            and pin(Path(inputs["research"])/"go2_gen2_engine.py") == LOADER,
            "different engine path or loader")
    physical = {k: host.inventory(Path(v)) for k,v in inputs.items()}
    inputs["cases"] = str(path)
    source = "{research}"
    if not parents and not root.name.startswith("teacher1234"):
        require(Path(inputs["research"]) == root/RESEARCH, "different teacher source tree")
        source = CONTAINER_RESEARCH
    stage = host.Stage("d2" if parents else "teacher", "workbench.research.experiments."+module,
                       ("--model", "{model}", "--source", source, "--config", "{sim_yaml}",
                        "--plan", "{cases}", "--output", "{run}/trials", "--engine", "{engine}"),
                       role="sim", gpu=True, timeout_s=2400, inputs=tuple(inputs), writes=("trials",),
                       runtime_sources=("sim_source", "protocol_source"))
    plan = host.Plan("optimized", "walking", {"probe": "public teacher acquisition only",
                     "optimized": True}, inputs, {}, [stage], "trials/receipt.json")
    return plan, data, names, physical


def _teacher_mounts(host, plan, physical, paths):
    # The normal import closure follows workbench packages only. This worker
    # also imports flat modules from its own directory after engine activation.
    tree = host.ROOT/RESEARCH
    require(plan.inputs["research"] == str(tree) and tree.resolve() == tree
            and host.inventory(tree) == physical["research"]
            and tree/"go2_gen2_teacher_run.py" in paths and "go2_gen2_engine.py" in physical["research"],
            "different teacher source closure")
    return (*(p for p in paths if not p.is_relative_to(tree)), tree)


def _executor(host, ref, plan, physical):
    stage, = plan.stages
    prefix = host.ROOT.parent.parent.parent
    if stage.module != TEACHER or host.ROOT.name.startswith("teacher1234"):
        return host.ScreenedSim(prefix, ref)
    # Only the isolated 1235+ A command binds the already declared, read-only
    # research input as a directory instead of overlapping individual files.
    # Keep the frozen command builder's resolved and live mount checks intact.
    path = host.ROOT/"workbench/tools/bench/compose.py"
    require(pin(path) == COMPOSE and stage.args[2:4] == ("--source", CONTAINER_RESEARCH),
            "unexpected 1206 compose builder or teacher source argument")
    spec = importlib.util.spec_from_file_location("workbench.tools.bench._teacher_compose", path)
    compose = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(compose)
    require(compose.ROOT == host.ROOT, "different restored compose tree")
    closure = compose.source_closure

    def mounts(*modules):
        require(modules == (TEACHER, "workbench.research.support.worker"), "unexpected teacher modules")
        return _teacher_mounts(host, plan, physical, closure(*modules))

    compose.source_closure = mounts
    mounts(TEACHER, "workbench.research.support.worker")

    class TeacherSim(host.ScreenedSim):
        command = compose.ComposeExecutor.command

    return TeacherSim(prefix, ref)


def receipt(host, folder, data, names):
    path = folder/"receipt.json"
    pin(path)
    rec = host.read(path)
    results = folder/"results"
    files = {name+".npz" for name in names}
    require(rec["accepted"] is True and rec["scope"] == "collection only, no motion verdict"
            and not results.is_symlink() and {p.name for p in results.iterdir()} == files
            and set(rec["files"]) == files, "different public acquisition receipt")
    if isinstance(data, dict):
        require(rec["input"] == data["check"] and rec["train"] is rec["promote"] is False,
                "different teacher receipt clock")
    for name in files:
        result = results/name
        require(pin(result) == rec["files"][name], "different result bytes")
        with zipfile.ZipFile(result) as z:
            require(z.testzip() is None and {"case.npy", "rows.npy", "write.npy"} <= set(z.namelist()),
                    "invalid trial archive")
    return rec["files"]


def _reference(host, physical):
    root = host.ROOT.parent
    source = root/"jobs-phase862overlap/optimized"
    previous = host.verify(source)
    require(previous["complete"] and previous["accepted"]
            and all(previous["inputs"][k] == physical[k] for k in host.dispatch.PATHS if k != "research")
            and pin(root/"jobs-supportempty03/optimized/work/trials/engine.json") == host.ENGINE
            and host.read(source/"work/trials/engine.json") ==
            host.read(root/"jobs-supportempty03/optimized/work/trials/engine.json"),
            "different reference installation inputs")
    ref = dict(previous["executor"], gpu_uuid=host.GPU)
    host.reference_check(ref)
    return ref


def execute(host, cases, source, dry):
    work, root = host.ROOT, host.ROOT.parent
    plan, data, names, physical = plan_for(host, cases)
    ref = _reference(host, physical)
    executor = _executor(host, ref, plan, physical)
    bundle = host.digest([physical, host.GPU, host.IMAGE])
    state = dict(experiment=work.name, job=plan.name, gpu=host.GPU, source=source,
                 cases=cases, screen_bundle=bundle, training=False, promote=False)
    if dry:
        with TemporaryDirectory(dir=root) as tmp:
            proof = executor.preflight(plan, Path(tmp))
            require(proof["gpu_uuid"] == host.GPU, "wrong GPU preflight")
        return dict(state, dry=True)
    require(os.path.samefile(8, root/"go2-gen2-gpu1.lock"), "wrong GPU1 lease")
    fcntl.flock(8, fcntl.LOCK_EX | fcntl.LOCK_NB)
    gpu = subprocess.check_output(["nvidia-smi", "-i", "1", "--query-gpu=uuid",
                                   "--format=csv,noheader"], text=True).strip()
    free = shutil.disk_usage(root).free
    require(gpu == host.GPU and free > 5*2**30, "wrong GPU1 or insufficient disk reserve")
    require(source_pin(work) == source and plan_for(host, cases) == (plan, data, names, physical),
            "changed acquisition before launch")
    job = root/("jobs-"+work.name)
    job.mkdir(exist_ok=False)
    state.update(pid=os.getpid(), started=time.time(), free=free)
    host.write_json(job/"state.json", state)
    path = job/plan.name
    done = threading.Event()
    monitor = threading.Thread(target=host.dispatch.watch_space, args=(job, done), daemon=True)
    monitor.start()
    try:
        host.run(plan, path, executor)
    finally:
        done.set()
        monitor.join()
    meta = host.verify(path)
    proof = meta["executor"]
    require(meta["accepted"] and meta["complete"] and proof["gpu_uuid"] == host.GPU
            and proof["roles"]["sim"]["image_id"] == proof["configured_sim_image"] == host.IMAGE
            and proof["reference_sim_image"] == host.PRIOR
            and proof["rehost"] == dict(trial=work.name, image=host.IMAGE, build=host.BUILD, engine=host.ENGINE)
            and meta["inputs"] == physical | {"cases": host.inventory(work/"plans/d2.json")}
            and pin(work/"plans/d2.json") == cases and source_pin(work) == source,
            "incomplete acquisition or different runtime inputs")
    audit = host.check_engine(root, path)
    require(audit == ENGINE_AUDIT, "different 1206 engine audit")
    verified = dict(job=plan.name, manifest=pin(path/"manifest.json"), result=pin(path/"work"/plan.result),
                    engine_audit=audit, files=receipt(host, path/"work/trials", data, names))
    host.write_json(job/"state.json", dict(state, verified=verified, finished=time.time(),
                                            free_after=shutil.disk_usage(root).free))
    return verified


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--rehost", required=True, type=Path)
    cli.add_argument("--cases", required=True)
    cli.add_argument("--source", required=True)
    cli.add_argument("--dry", action="store_true")
    args = cli.parse_args()
    work = Path.cwd()
    require(TRIAL.fullmatch(work.name) and source_pin(work) == args.source, "different restored source")
    print(json.dumps(execute(_load(work, args.rehost), args.cases, args.source, args.dry), sort_keys=True))


if __name__ == "__main__":
    main()
