"""Read one acquired public A/D2 pair using the staged plans and local receipts."""
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

import numpy as np

from . import go2_gen2_deadline_teacher_pair as judge
from .go2_gen2_deadline_transfer_pairs import contents, require
from .go2_robust_acceptance_registry import parse
from ..support import go2_gen2_deadline_teacher_dispatch as dispatch


ENGINE = "5ab8fcd196b83ff89b84fdc62349d4d656442f8ea986aa57858658e2c1b0d03e"
AUDIT = "9bc5b980d7e3de02a67450eaa576753092c5806d7e4614e753ebc0e1808f602b"


def _read(path, pin=None):
    return parse(contents(path,pin).decode())


def _plans(root, scene, seed):
    require(type(seed) is int and seed in dispatch.PINS and root.name == f"dr{seed}"
            and not root.is_symlink(), "wrong 1234 seed root")
    meta = dispatch.metadata(root,dict(meta=dispatch.PINS[seed], seed=seed))
    require(scene in meta["scenes"] and len(meta["files"]) == 1077
            and meta["actor"] == judge.V10[seed] and meta["plan"] == judge.trial.PLAN
            and meta["student"] == judge.binding.BINDING and meta["training_only"] is True
            and meta["sealed"] is False, "different teacher inventory")
    item = meta["scenes"][scene]
    def load(name):
        path = root/item[name]
        require(not path.parent.is_symlink(), "indirect plan")
        return _read(path,meta["files"][item[name]])
    data, panel = load("a_plan"),load("d2_plan")
    a = judge.trial.materialize(data["row"],data["manifest"],seed)
    d = panel[item["index"]]
    expected = dict(seed=seed,name=a.case["name"],scene=scene,case=judge.digest(a.case),
                    model=a.record["model"],command=a.record["command_sha256"],arm=a.record["arm_sha256"])
    require(data["seed"] == seed and data["check"] == expected and item["case"] == expected["case"]
            and len(panel) == 4 and item["a"] == a.case["name"] and item["d2"] == d["name"]
            and a.case["scene"] == scene == d["scene"] and d["robust"]["sha256"] == meta["actor"]
            and d == dict(data["row"],name="actor-"+data["row"]["name"],robust=d["robust"])
            and np.array_equal(judge.motion.gates.commanded(d,judge.trial.END),a.command),
            "unpaired A and D2 plans")
    plan = judge.Pair(a,dict(d,boot=True),meta["files"][item["d2_plan"]])
    return meta,item,plan,expected,{r["name"]+".npz" for r in panel}


def _capture(top, meta, job, plan, name, files, expected=None):
    folder = top/("jobs-"+job)
    run = folder/"optimized"
    trials = run/"work/trials"
    results = trials/"results"
    require(not any(p.is_symlink() for p in (folder,run,run/"work",trials,results)),
            "indirect acquisition directory")
    state = _read(folder/"state.json")
    proof = state["verified"]
    _,source = dispatch.layout(meta,plan)
    pin = meta["files"][plan]
    require(state["experiment"] == job and state["gpu"] == dispatch.GPU and state["cases"] == pin
            and state["source"] == source and state["job"] == proof["job"] == "optimized"
            and state["training"] is state["promote"] is False
            and proof["engine_audit"] == AUDIT, "different registered acquisition")
    m = _read(run/"manifest.json",proof["manifest"])
    executor = m["executor"]
    require(m["accepted"] is m["complete"] is True and executor["gpu_uuid"] == dispatch.GPU
            and executor["rehost"]["trial"] == job and executor["rehost"]["engine"] == ENGINE
            and m["inputs"]["cases"]["."]["sha256"] == pin, "different acquisition manifest")
    if expected is None:
        require(m["inputs"][f"dr{meta['seed']}_v10"]["."]["sha256"] == meta["actor"],
                "different acquired checkpoint")
    artifacts = m["artifacts"]
    def artifact(path, stamp):
        require(artifacts["work/trials/"+path]["sha256"] == stamp, "different artifact "+path)
        return contents(trials/path,stamp)
    artifact("engine.json",ENGINE)
    contents(trials/"engine-audit.json",AUDIT)
    rec = parse(artifact("receipt.json",proof["result"]).decode())
    require(rec["accepted"] is True and rec["scope"] == "collection only, no motion verdict"
            and rec["files"] == proof["files"] and set(rec["files"]) == files
            and {p.name for p in results.iterdir()} == files, "different receipt inventory")
    if expected is not None:
        require(rec["input"] == expected and rec["train"] is rec["promote"] is False,
                "different teacher receipt")
    selected = None
    for file, stamp in rec["files"].items():
        raw = artifact("results/"+file,stamp)
        if file == name+".npz":
            selected = raw
    require(selected is not None,"missing paired trace")
    return selected, dict(job=job,receipt=proof["result"],manifest=proof["manifest"],
                          plan=pin,source=source,sha256=sha256(selected).hexdigest())


def _student(top, meta, item, panel, seed, study):
    require(type(study) is int and 1234 <= study <= 1239, "unregistered D2 study")
    p = item["d2_plan"]
    job = f"teacher{study}{seed-226100}"+Path(p).stem
    return _capture(top,meta,job,p,item["d2"],panel)


def d2_verified(root, top, scene, seed, *, study=1234):
    """Verify the original student acquisition before spending a teacher rollout."""
    meta,item,plan,_,panel = _plans(Path(root),scene,seed)
    raw, receipt = _student(Path(top),meta,item,panel,seed,study)
    with np.load(BytesIO(raw),allow_pickle=False) as z:
        require(len(set(z.files)) == len(z.files) and judge.digest(judge.metadata(z,"case")) ==
                judge.digest(plan.d2) and str(z["plan_hash"]) == plan.panel
                and str(z["rl_checkpoint"]) == meta["actor"]
                and np.asarray(z["rl_updates"]).item() == 10, "different reused D2 scene or policy")
    return receipt


def pair(root, top, scene, seed, *, study=1234, d2_study=None):
    """A failed motion can still have an exactly matched physical start."""
    require(type(study) is int and 1234 <= study <= 1239, "unregistered teacher study")
    student = study if d2_study is None else d2_study
    require(type(student) is int and 1234 <= student <= study, "unregistered D2 study")
    root,top = Path(root),Path(top)
    meta,item,plan,expected,panel = _plans(root,scene,seed)
    p = item["a_plan"]
    job = f"teacher{study}{seed-226100}"+Path(p).stem
    a,ra = _capture(top,meta,job,p,item["a"],{item["a"]+".npz"},expected)
    d,rd = _student(top,meta,item,panel,seed,student)
    with np.load(BytesIO(a),allow_pickle=False) as left, np.load(BytesIO(d),allow_pickle=False) as right:
        require(len(set(left.files)) == len(left.files) and len(set(right.files)) == len(right.files),
                "duplicate NPZ fields")
        report = judge.compare(None,seed,left,right,inputs={(seed,scene):plan})
    matched = (report["A"].get("solver_meta") is not None
               and report.get("common_inputs_ticks") is not None
               and all(report[k].get("physical") is not None for k in ("A","D2")))
    report.update(study=study, matched_start=matched, bundle=meta["sha256"],
                  receipts=dict(A=ra,D2=rd), hashes=[ra["sha256"],rd["sha256"]])
    if d2_study is not None:
        report["d2_study"] = student
    return json.loads(json.dumps(report,allow_nan=False,default=lambda v:v.tolist()))
