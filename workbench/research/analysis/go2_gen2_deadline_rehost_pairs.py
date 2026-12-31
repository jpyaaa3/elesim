"""Audit signed 1206 public pulses against their same-image, same-seed controls."""
from argparse import ArgumentParser
from datetime import datetime, timedelta
from hashlib import sha256
import json
from pathlib import Path

from . import go2_gen2_deadline_swing_pairs as swing
from .go2_gen2_deadline_fresh_report import DRAW, marks, provenance


pairs = swing.pairs
require = pairs.require
IMAGE = "sha256:158b50f53ca8199ec83421f78dd807add41f97a531c3125c72f65bffdaf94d7d"
STUDIES = (swing.PUBLIC_REGRESSION, "swing-plus", "swing-minus")
SUFFIXES = ("11", "12", "21", "22")


def frozen_jobs(base, pin):
    stage = base/"v2-frozen1206"
    if pin is None:
        pin = marks(stage/"result.sha256")[Path("inputs.json")]
    inputs = pairs.read(stage/"inputs.json", pin)
    jobs = inputs["jobs"]
    require(inputs["public"] is inputs["input_only"] is True
            and inputs["sealed"] is inputs["promote"] is False
            and inputs["image"] == IMAGE and inputs["draw"] == DRAW
            and inputs["references"] == swing.registry.REFERENCES
            and set(jobs) == {f"1206{i}{j}" for i in (1, 2) for j in range(3)},
            "wrong 1206 public inventory")
    for i in (1, 2):
        parent = jobs[f"1206{i}0"]
        for j, study in enumerate(STUDIES):
            number = f"1206{i}{j}"
            job = jobs[number]
            groups = {f"control{number}b{b}": panel for b, panel in enumerate(swing.registry.PANELS)}
            expected = dict(board=1, seed=226100+i, groups=groups, study=study,
                            roles="reference" if j else "controls")
            reference = f"v2-control1206{i}0" if j else f"v2-control1193{i}0"
            require(job["spec"] == expected and job["reference"] == reference
                    and job["inputs"] == parent["inputs"] and len(job["plans"]) == 2
                    and (job["code"] == swing.registry.BASELINE_CODE) == (j == 0),
                    "wrong job binding "+number)
        plus, minus = jobs[f"1206{i}1"], jobs[f"1206{i}2"]
        require(plus["plans"] == minus["plans"] and plus["code"] != minus["code"],
                "unmatched swing pair")
    return jobs, inputs["engine_loader"]


def authority(kit, frozen, records, loader):
    """Check authorizations through both acquisition and capture manifests."""
    spec = frozen["spec"]
    queue = kit.parent/"v2-deadline968"/kit.name
    job = pairs.read(queue/"job.json")
    files = marks(kit/"files.sha256")
    pairs.contents(kit/"run.sh", files[Path("run.sh")])
    require(job["require"] == [frozen["reference"]] and job["priority"] == frozen["priority"]
            and job["trials"] == list(spec["groups"])
            and pairs.read(kit/"request.json", files[Path("request.json")]) == spec,
            "different registration")
    tag = "dr"+str(spec["seed"])
    stage = marks(kit/"stage.sha256")
    acquired = marks(kit/"acquisition.ok")
    field = kit.parent.parent/"go2-gen2-v2-field413"
    if spec["roles"] == "controls":
        require({p.name for p in marks(kit/"review.ok")} == {
            "migration.json", "scores.json", "files.sha256", "stage.sha256",
            "registration.json", "acquisition.ok"}, "missing baseline migration")
        proof = pairs.read(kit/"migration.json")
        require(proof["reproduced"] is proof["public"] is True
                and proof["sealed"] is proof["promote"] is False and proof["image"] == IMAGE
                and "v2-control"+proof["reference"] == frozen["reference"]
                and len(proof["rows"]) == 32
                and {(r["role"], r["scene"], r["current"]) for r in proof["rows"]
                     if r["changed"] == [] and r["outcome_equal"] is True} ==
                    {(role, scene, row["evidence"]["hash"]) for role, group in records.items()
                     for scene, row in group.items()}, "unverified migration")
    modules = kit/"modules.json"
    require("go2_gen2_engine.py" not in frozen["modules"]
            and pairs.read(modules, acquired[modules]) == {**frozen["modules"], "go2_gen2_engine.py": loader},
            "different engine loader or controller modules")
    require(pairs.read(kit/"registration.json") == dict(spec, core=kit.name, tag=tag,
            role=frozen["role"], source=sha256(pairs.contents(kit/"stage.sha256")).hexdigest())
            and stage[kit/tag/"role.json"] == acquired[kit/tag/"role.json"] == frozen["role"],
            "wrong role")
    for filename in ("files.sha256", "stage.sha256"):
        pairs.contents(kit/filename, acquired[kit/filename])
    for (trial, panel), plan in zip(spec["groups"].items(), frozen["plans"], strict=True):
        auth_file = kit/(trial+".auth.json")
        capture = kit/(trial+".capture.ok")
        pairs.contents(capture, acquired[capture])
        pins = marks(capture)
        plan_file = field/trial/"plans/d2.json"
        receipt = field/("jobs-"+trial)/"optimized/work/trials/receipt.json"
        require(pins[auth_file] == acquired[auth_file] and pins[plan_file] == acquired[plan_file]
                == stage[kit/tag/"plans"/(panel+".json")] == plan, "changed acquisition")
        auth = pairs.read(auth_file, pins[auth_file])
        require(auth["image"] == IMAGE and auth["gpu_uuid"] == pairs.GPU and auth["trial"] == trial
                and auth["role"] == frozen["role"] and auth["cases"] == plan,
                "wrong 1206 authorization")
        for role, rows in records.items():
            batch = [r for r in rows.values() if r["evidence"]["job"] == trial]
            require(len(rows) == 16 and len(batch) == 8, "wrong panel size")
            for row in batch:
                ev = row["evidence"]
                require(row["arm"]["mode"] == ("H" if panel == "m2-weak" else "G")
                        and ev["code"] == frozen["code"] and ev["plan"] == plan
                        and ev["gpu"] == pairs.GPU and ev["receipt"] == pins[receipt]
                        and ev["name"].startswith(pairs.ROLES[role]+"-")
                        and Path(ev["name"]).name == ev["name"], "unregistered trial")


def review(base, suffix, pin=None):
    require(suffix in SUFFIXES, "expected a signed 1206 suffix")
    base = Path(base).resolve()
    jobs, loader = frozen_jobs(base, pin)
    number = "1206"+suffix
    frozen, control = jobs[number], jobs[number[:-1]+"0"]
    name, reference = "v2-control"+number, frozen["reference"]
    seed, study = frozen["spec"]["seed"], frozen["spec"]["study"]
    ref_pin, data = pairs.verified(base, reference, seed, swing.PUBLIC_REGRESSION)
    authority(base/reference, control, data, loader)
    rows, missing, _ = provenance(base, number, seed, frozen, study=study)
    original = data["parent"]
    require(not missing and rows.keys() == original.keys(), "missing pulse or different scenes")
    authority(base/name, frozen, {"parent": rows}, loader)
    config = study, set(original)
    field = base.parent/"go2-gen2-v2-field413"
    compared = []
    for scene, before in original.items():
        require(rows[scene]["scene"] == scene, "changed scene")
        compared.append(swing.compare(field, before, rows[scene], seed, config))
    result = pairs.read(base/"v2-deadline968"/name/"result.json")
    return dict(name=name, seed=seed, study=study, reference=reference, review=result["review"],
                reference_review=ref_pin, public=True, promote=False, rows=compared)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("suffix", choices=SUFFIXES)
    parser.add_argument("--pin", required=True)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    base = Path.cwd().parent
    queue = base/"v2-deadline968"
    name = "v2-control1206"+args.suffix
    jobs, _ = frozen_jobs(base, args.pin)
    job = jobs["1206"+args.suffix]
    limit = datetime.now(swing.KST)+timedelta(seconds=6*3960+120)
    require(swing.wait_for(queue, queue/name/"result.json", limit, [job["reference"], name]),
            "incomplete 1206 comparison")
    data = review(base, args.suffix, args.pin)
    payload = (json.dumps(data, allow_nan=False, sort_keys=True)+"\n").encode()
    with args.out.open("xb") as stream:
        stream.write(payload)
    print(name, sha256(payload).hexdigest(),
          sum(row["writer"]["first"] is not None for row in data["rows"]), flush=True)


if __name__ == "__main__":
    main()
