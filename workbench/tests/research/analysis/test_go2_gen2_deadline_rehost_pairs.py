"""Build a complete synthetic acquisition chain, with no solver or GPU."""
from hashlib import sha256
import json
from pathlib import Path

import pytest


@pytest.fixture
def audit(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[4]/"payload/runtime/docker/sim/app"))
    from workbench.research.analysis import go2_gen2_deadline_rehost_pairs
    return go2_gen2_deadline_rehost_pairs


def put(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = (value if isinstance(value, str) else json.dumps(value, sort_keys=True)).encode()
    path.write_bytes(raw)
    return sha256(raw).hexdigest()


def marks(path, pins):
    return put(path, "".join(f"{v}  {k}\n" for k, v in pins.items()))


def inventory(a):
    jobs = {}
    for i in (1, 2):
        for j, study in enumerate(a.STUDIES):
            n = f"1206{i}{j}"
            groups = {f"control{n}b{k}": p for k, p in enumerate(a.swing.registry.PANELS)}
            spec = dict(board=1, seed=226100+i, groups=groups, study=study,
                        roles="reference" if j else "controls")
            jobs[n] = dict(spec=spec, inputs={"draw": a.DRAW}, role="a"*64,
                           plans=[str(k)*64 for k in ((1, 2) if j else (3, 4))], modules={"trial.py": "b"*64},
                           code=study if j else a.swing.registry.BASELINE_CODE, priority=int(n),
                           reference=f"v2-control1206{i}0" if j else f"v2-control1193{i}0")
    return dict(draw=a.DRAW, public=True, input_only=True, promote=False, sealed=False, jobs=jobs,
                image=a.IMAGE, engine_loader="e"*64, references=a.swing.registry.REFERENCES)


def freeze(base, data):
    folder = base/"v2-frozen1206"
    pin = put(folder/"inputs.json", data)
    marks(folder/"result.sha256", {"inputs.json": pin})
    return pin


def collect(a, base, data, n, *, image=None, loader=None, migration=True):
    item = data["jobs"][n]
    spec = item["spec"]
    name = "v2-control"+n
    kit = base/name
    queue = base/"v2-deadline968"/name
    field = base.parent/"go2-gen2-v2-field413"
    tag = "dr"+str(spec["seed"])
    trials = list(spec["groups"])
    request = put(kit/"request.json", spec)
    files = marks(kit/"files.sha256", {"run.sh": put(kit/"run.sh", n), "request.json": request})
    job = dict(require=[item["reference"]], pin=files, kit=name, gpu=1, uuid=a.pairs.GPU,
               priority=int(n), trials=trials)
    req = put(queue/"job.json", job)
    put(queue/"intent.json", dict(request=req))
    stage = {kit/tag/"role.json": item["role"]}
    modules = dict(item["modules"], **{"go2_gen2_engine.py": loader or data["engine_loader"]})
    acquired = {**stage, kit/"files.sha256": files, kit/"modules.json": put(kit/"modules.json", modules)}
    records = {"parent": {}}
    if spec["roles"] == "controls":
        records["off"] = {}
    for k, trial in enumerate(trials):
        panel = spec["groups"][trial]
        plan = item["plans"][k]
        stage[kit/tag/"plans"/(panel+".json")] = plan
        auth = kit/(trial+".auth.json")
        acquired[auth] = put(auth, dict(trial=trial, image=image or a.IMAGE, gpu_uuid=a.pairs.GPU,
                                        role=item["role"], cases=plan))
        receipt = field/("jobs-"+trial)/"optimized/work/trials/receipt.json"
        plan_path = field/trial/"plans/d2.json"
        acquired[plan_path] = plan
        capture = kit/(trial+".capture.ok")
        acquired[capture] = marks(capture, {auth: acquired[auth], receipt: "c"*64, plan_path: plan})
        for role, rows in records.items():
            for idx in range(8):
                scene = f"{k}-{idx}"
                evidence = dict(job=trial, plan=plan, receipt="c"*64, gpu=a.pairs.GPU, code=item["code"],
                                hash=sha256((trial+role+scene).encode()).hexdigest(),
                                name=a.pairs.ROLES[role]+"-"+scene)
                rows[scene] = dict(scene=scene, evidence=evidence, updates=10, fault="",
                                   arm={"mode": "HG"[k]}, **dict.fromkeys(a.pairs.FLAGS, True))
    staged = acquired[kit/"stage.sha256"] = marks(kit/"stage.sha256", stage)
    review = {kit/"files.sha256": files, kit/"stage.sha256": staged}
    review[kit/"registration.json"] = put(kit/"registration.json",
                                          dict(spec, core=name, tag=tag, role=item["role"], source=staged))
    review[kit/"acquisition.ok"] = marks(kit/"acquisition.ok", acquired)
    scores = dict(public=True, promote=False, sealed=False, study=spec["study"],
                  seed=spec["seed"], records=records)
    review[kit/"scores.json"] = put(kit/"scores.json", scores)
    if migration and spec["roles"] == "controls":
        rows = [dict(role=role, scene=scene, current=row["evidence"]["hash"], changed=[], outcome_equal=True)
                for role, group in records.items() for scene, row in group.items()]
        proof = dict(rows=rows, reproduced=True, public=True, sealed=False, promote=False,
                     image=a.IMAGE, reference="1193"+n[-2:])
        review[kit/"migration.json"] = put(kit/"migration.json", proof)
    verified = marks(kit/"review.ok", review)
    put(queue/"result.json", dict(request=req, review=verified, state="verified", code=0))
    return verified


@pytest.mark.parametrize("suffix", ["11", "12", "21", "22"])
def test_only_same_image_baseline(audit, tmp_path, monkeypatch, suffix):
    data = inventory(audit)
    pin = freeze(tmp_path, data)
    baseline = "1206"+suffix[0]+"0"
    number = "1206"+suffix
    left = collect(audit, tmp_path, data, baseline)
    right = collect(audit, tmp_path, data, number)

    def compare(field, old, new, seed, config):
        assert old["evidence"]["job"].startswith("control"+baseline)
        assert new["evidence"]["job"].startswith("control"+number)
        assert config[0] == audit.STUDIES[int(suffix[1])] and len(config[1]) == 16
        assert seed == 226100+int(suffix[0])
        return {"writer": {"first": None}}

    monkeypatch.setattr(audit.swing, "compare", compare)
    result = audit.review(tmp_path, suffix, pin)
    assert result == audit.review(tmp_path, suffix)
    assert result["reference"] == "v2-control"+baseline and result["reference_review"] == left
    assert result["review"] == right and len(result["rows"]) == 16 and not result["promote"]


@pytest.mark.parametrize("number,change", [
    ("120610", {"image": "sha256:"+"1"*64}), ("120611", {"image": "sha256:"+"1"*64}),
    ("120610", {"migration": False}), ("120611", {"loader": "d"*64}),
])
def test_even_fully_rehashed_wrong_inputs_fail(audit, tmp_path, number, change):
    data = inventory(audit)
    pin = freeze(tmp_path, data)
    for n in ("120610", "120611"):
        collect(audit, tmp_path, data, n, **(change if n == number else {}))
    with pytest.raises(ValueError, match="authorization|migration|engine loader"):
        audit.review(tmp_path, "11", pin)


def test_reject_old_or_cross_seed_reference_and_bad_pin(audit, tmp_path):
    data = inventory(audit)
    freeze(tmp_path, data)
    with pytest.raises(ValueError, match="changed input"):
        audit.review(tmp_path, "11", "0"*64)
    for wrong in ("v2-control119310", "v2-control120620"):
        data["jobs"]["120611"]["reference"] = wrong
        with pytest.raises(ValueError, match="job binding"):
            audit.review(tmp_path, "11", freeze(tmp_path, data))
