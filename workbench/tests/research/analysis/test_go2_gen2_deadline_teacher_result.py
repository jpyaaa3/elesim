"""Public teacher result chain, independent of the simulator or server."""
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def result(monkeypatch):
    root = Path(__file__).resolve().parents[4]
    monkeypatch.syspath_prepend(str(root/"payload/runtime/docker/sim/app"))
    monkeypatch.syspath_prepend(str(root/"payload/runtime/common/protocol"))
    from workbench.research.analysis import go2_gen2_deadline_teacher_result
    return go2_gen2_deadline_teacher_result


def put(path,data):
    if not isinstance(data,bytes):
        data = json.dumps(data,sort_keys=True,allow_nan=False).encode()
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_bytes(data)
    return sha256(data).hexdigest()


def capture(result,top,meta,name,key,names,check,student=None):
    job = top/("jobs-"+name)
    run = job/"optimized"
    trials = run/"work/trials"
    files = {}
    for item in names:
        f = BytesIO()
        fields = {} if student is None or student.d2["name"] != item else dict(
            case=json.dumps(student.d2),plan_hash=student.panel,
            rl_checkpoint=meta["actor"],rl_updates=10)
        np.savez(f,name=item,**fields)
        files[item+".npz"] = put(trials/"results"/(item+".npz"),f.getvalue())
    rec = dict(accepted=True,scope="collection only, no motion verdict",files=files)
    if check:
        rec.update(input=check,train=False,promote=False)
    stamp = put(trials/"receipt.json",rec)
    audit = put(trials/"engine-audit.json",b"audit")
    engine = put(trials/"engine.json",b"engine")
    artifacts = {"work/trials/results/"+k:dict(sha256=v) for k,v in files.items()}
    artifacts["work/trials/engine.json"] = dict(sha256=engine)
    artifacts["work/trials/receipt.json"] = dict(sha256=stamp)
    inputs = dict(cases={".":dict(sha256=meta["files"][key])})
    if not check:
        inputs["dr226101_v10"] = {".":dict(sha256=meta["actor"])}
    executor = dict(gpu_uuid=result.dispatch.GPU,rehost=dict(trial=name,engine=engine))
    manifest = put(run/"manifest.json",dict(complete=True,accepted=True,inputs=inputs,
                                           executor=executor,artifacts=artifacts))
    proof = dict(job="optimized",engine_audit=audit,result=stamp,manifest=manifest,files=files)
    _,source = result.dispatch.layout(meta,key)
    put(job/"state.json",dict(verified=proof,experiment=name,job="optimized",gpu=result.dispatch.GPU,
                              training=False,promote=False,cases=meta["files"][key],source=source))
    return trials


def test_real_registered_inputs_and_synthetic_acquisition(result,tmp_path,monkeypatch):
    from workbench.research.support import go2_gen2_deadline_teacher_bundle as bundle
    base = Path(__file__).resolve().parents[3]/"evidence/generated/go2-gen2-1222g1/inc235/bound320"
    if not (base/"v2-review1233/teacher-input.json").is_file() or not (base.parents[1]/bundle.pre.source.ARCHIVE).is_file():
        pytest.skip("requires archived public inputs")
    seed = 226101
    files,meta = bundle.prepare(base,seed)
    root,top = tmp_path/"dr226101",tmp_path/"top"
    put(root/"meta.json",meta)
    for k,v in files.items():
        if k.startswith("plans/"):
            put(root/k,v)
    for scene in meta["scenes"]:
        _,item,plan,check,panel = result._plans(root,scene,seed)
        assert plan.a.case["scene"]==plan.d2["scene"]==scene and len(panel)==4
    scene,item = next(iter(meta["scenes"].items()))
    _,_,plan,check,panel = result._plans(root,scene,seed)
    monkeypatch.setattr(result,"AUDIT",sha256(b"audit").hexdigest())
    monkeypatch.setattr(result,"ENGINE",sha256(b"engine").hexdigest())
    capture(result,top,meta,"teacher12341ag0",item["a_plan"],[item["a"]],check)
    folder = capture(result,top,meta,"teacher12341d2g",item["d2_plan"],
                     [s[:-4] for s in panel],None,plan)
    receipt = result.d2_verified(root,top,scene,seed)
    assert receipt["job"]=="teacher12341d2g"
    def compare(base,s,left,right,*,inputs):
        assert s==seed and base is None and inputs[s,scene].panel==plan.panel
        assert str(left["name"])==item["a"] and str(right["name"])==item["d2"]
        return dict(A=dict(solver_meta={},physical={},fault="body_envelope"),
                    D2=dict(physical={}),outcome="neither",common_inputs_ticks=np.int64(110))
    monkeypatch.setattr(result.judge,"compare",compare)
    data = result.pair(root,top,scene,seed)
    assert data["matched_start"] and data["outcome"]=="neither"
    assert data["receipts"]["D2"]["job"]=="teacher12341d2g"
    assert data["A"]["fault"]=="body_envelope" and json.dumps(data)
    assert "d2_study" not in data and receipt==data["receipts"]["D2"]
    capture(result,top,meta,"teacher12351ag0",item["a_plan"],[item["a"]],check)
    with pytest.raises(ValueError,match="teacher12351d2g"):
        result.pair(root,top,scene,seed,study=1235)
    replay = result.pair(root,top,scene,seed,study=1235,d2_study=1234)
    assert replay["d2_study"] == 1234 and replay["study"] == 1235
    assert replay["receipts"]["A"]["job"]=="teacher12351ag0"
    assert replay["receipts"]["D2"]==receipt and replay["matched_start"]
    other = next(file for file in panel if file!=item["d2"]+".npz")
    put(folder/"results"/other,b"changed")
    with pytest.raises(ValueError,match="changed input"):
        result.pair(root,top,scene,seed)
    with pytest.raises(ValueError,match="changed input"):
        result.d2_verified(root,top,scene,seed)
    with pytest.raises(ValueError,match="changed input"):
        result.pair(root,top,scene,seed,study=1235,d2_study=1234)
    put(root/item["a_plan"],b"changed")
    with pytest.raises(ValueError,match="changed input"):
        result.pair(root,top,scene,seed)


def test_missing_or_unrecognized_bindings_cannot_be_compared(result,tmp_path):
    for seed in (226101.,226103,True):
        with pytest.raises(ValueError,match="seed root"):
            result.pair(tmp_path,tmp_path,"scene",seed)
    with pytest.raises(ValueError,match="study"):
        result.pair(tmp_path,tmp_path,"scene",226101,study=1233)
    for study in (1233,1234.,True,1236):
        with pytest.raises(ValueError,match="D2 study"):
            result.pair(tmp_path,tmp_path,"scene",226101,study=1235,d2_study=study)
