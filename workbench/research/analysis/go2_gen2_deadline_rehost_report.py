"""Verify the 1206 baseline replay and compare both pulse signs within the new Sim."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import time

from . import go2_gen2_deadline_rehost_pairs as audit
from . import go2_gen2_deadline_swing_report as signed
from .go2_gen2_deadline_transfer_pairs import read, contents, source, require
from .go2_gen2_deadline_panel_report import verified
from ..support.go2_gen2_deadline_migration import compare_controls, ENGINE_PIN
from ..support.go2_gen2_deadline_rehost import IMAGE, ENGINE, GPU, PRIOR, BUILD
from ..experiments.go2_gen2_matching_engine import NATIVE, STATIONARY, PATCHES

INPUTS = "75006e442c6dd656edab2bf1b157a66f65104095a9fef079e5a582aa2359bce9"


def field(base, number, server):
    return base.parent/"go2-gen2-v2-field413" if server else base/("v2-raw"+number[:4])


def engine(base, number, frozen, server):
    kit = base/("v2-control"+number)
    request = frozen["spec"]
    queue = base/"v2-deadline968"/kit.name
    job = read(queue/"job.json")
    require(job["require"] == [frozen["reference"]] and job["gpu"] == 1 and job["uuid"] == GPU,
            "different GPU or prerequisite")
    review = audit.marks(kit/"review.ok")
    remote, = {p.parent for p in review}
    migration = number in ("120610", "120620")
    require(remote.name == kit.name and len(review) == (6 if migration else 5)
            and ((remote/"migration.json" in review) == migration),
            "wrong job inventory")
    for p, digest in review.items():
        contents(kit/p.name, digest)
    files = audit.marks(kit/"files.sha256")
    contents(kit/"files.sha256",job["pin"])
    contents(kit/"run.sh",files[Path("run.sh")])
    require(read(kit/"request.json", files[Path("request.json")]) == request, "changed job request")
    acquired = audit.marks(kit/"acquisition.ok")
    modules = read(kit/"modules.json",acquired[remote/"modules.json"])
    require(modules == {**frozen["modules"], "go2_gen2_engine.py":ENGINE_PIN},
            "changed physical worker")
    for name, plan in zip(request["groups"], frozen["plans"], strict=True):
        top = field(base, number, server)/("jobs-"+name)
        path = top/"optimized"
        folder = path/"work/trials"
        proof = read(top/"state.json")["verified"]
        capture = kit/(name+".capture.ok")
        contents(capture, acquired[remote/capture.name])
        pins = audit.marks(capture)
        jobpath = remote.parent.with_name("go2-gen2-v2-field413")/("jobs-"+name)/"optimized"
        require(pins[jobpath/"manifest.json"] == proof["manifest"]
                and pins[jobpath/"work/trials/engine.json"] == ENGINE
                and pins[jobpath/"work/trials/receipt.json"] == proof["result"]
                and acquired[remote/(name+".auth.json")] == pins[remote/(name+".auth.json")],
                "different engine or manifest")
        auth = read(kit/(name+".auth.json"), acquired[remote/(name+".auth.json")])
        meta = read(path/"manifest.json",proof["manifest"])
        evidence = meta["executor"]
        audit_data = read(folder/"engine-audit.json", proof["engine_audit"])
        contents(folder/"receipt.json", proof["result"])
        contents(folder/"engine.json", ENGINE)
        require(meta["accepted"] and meta["complete"] and auth["image"] == IMAGE
                and auth["trial"] == name and auth["gpu_uuid"] == evidence["gpu_uuid"] == GPU
                and auth["cases"] == meta["inputs"]["cases"]["."]["sha256"] == plan
                and auth["role"] == frozen["role"] and evidence["reference_sim_image"] == PRIOR
                and evidence["configured_sim_image"] == evidence["roles"]["sim"]["image_id"] == IMAGE
                and evidence["rehost"] == dict(image=IMAGE,trial=name,build=BUILD,engine=ENGINE)
                and audit_data["engine_sha256"] == ENGINE and audit_data["loaded_native"] == NATIVE
                and audit_data["stationary"] == STATIONARY and audit_data["patches"] == PATCHES,
                "different audited engine")


def baseline(base, seed, server=False):
    jobs, loader = audit.frozen_jobs(base, INPUTS)
    require(loader == ENGINE_PIN, "unexpected engine verifier")
    suffix = str(seed-226100)+"0"
    number, prior = "1206"+suffix, "1193"+suffix
    name = "v2-control"+number
    engine(base, number, jobs[number], server)
    # The signed manifest contains the original installation's absolute paths.
    # Recheck local bytes by basename after engine() validates the single job directory.
    review = read(base/"v2-deadline968"/name/"result.json")["review"]
    records = verified(base,name,seed,audit.swing.PUBLIC_REGRESSION,review)
    proof = read(base/name/"migration.json")
    existing = audit.swing.registry.REFERENCES[prior]
    original = read(base/("v2-control"+prior)/"scores.json",existing["scores"])["records"]
    def archived(_, row):
        tag = row["evidence"]["job"].removeprefix("control")
        require(tag[:6] in (number,prior), "different reference")
        return source(field(base,tag,server), row)
    checks = compare_controls(None,original,records,archived)
    require(proof["reproduced"] is True and proof["image"] == IMAGE and proof["reference"] == prior
            and proof["public"] is True and proof["sealed"] is proof["promote"] is False
            and sorted(checks,key=lambda x:(x["role"],x["scene"])) ==
                sorted(proof["rows"],key=lambda x:(x["role"],x["scene"]))
            and all(not x["changed"] and x["outcome_equal"] for x in checks),
            "different physical baseline replay")
    return review, records


def checked(base, seed, sign, controls, server):
    review, records = controls
    number = f"1206{seed-226100}{sign}"
    name = "v2-control"+number
    frozen = audit.frozen_jobs(base, INPUTS)[0][number]
    engine(base,number,frozen,server)
    spec = frozen["spec"]
    scores, missing, _ = audit.provenance(base,number,seed,frozen,study=spec["study"])
    root = field(base,number,server)
    path = base/"v2-review1206"/(name+".json")
    data = read(path)
    expected = read(base/"v2-deadline968"/name/"result.json")["review"]
    require(not missing and scores.keys() == records["parent"].keys()
            and data["reference"] == frozen["reference"] and data["seed"] == seed
            and data["study"] == spec["study"] and data["name"] == name
            and data["reference_review"] == review and data["review"] == expected
            and data["public"] is True and data["promote"] is False, "wrong reviewed probe")
    config = spec["study"], set(scores)
    compared = {}
    for scene, old in records["parent"].items():
        row = scores[scene]
        require(row["evidence"]["code"] == frozen["code"], "different pulse worker")
        compared[scene] = audit.swing.compare(root, old, row, seed, config)
        for sample in (old,row):
            with source(root,sample) as z:
                signed.motor(z)
    count = sum(r["writer"]["first"] is not None for r in compared.values())
    require(len(compared) == len(data["rows"]) == 16
            and {r["scene"]:r for r in data["rows"]} == compared
            and contents(path.with_suffix(".log")).decode().split() ==
                [name, sha256(contents(path)).hexdigest(), str(count)], "independent audit mismatch")
    return compared


def report(base, seeds, server):
    comparisons = {}
    for seed in seeds:
        controls = baseline(base,seed,server)
        comparisons[seed] = tuple(checked(base,seed,i,controls,server) for i in (1,2))
    return signed.render(comparisons, "1206에서 같은 Sim으로 다시 수집한 v10과 앞·뒤 보정")


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("base", type=Path)
    cli.add_argument("--server", action="store_true")
    cli.add_argument("--seed", type=int, choices=(226101,226102), action="append")
    cli.add_argument("--wait", type=int, default=0)
    cli.add_argument("--out", type=Path)
    args = cli.parse_args()
    seeds = args.seed or [226101,226102]
    limit = time.monotonic()+args.wait
    for seed in seeds:
        for suffix in ("1","2"):
            log = args.base/f"v2-review1206/v2-control1206{seed-226100}{suffix}.log"
            while args.wait and time.monotonic() < limit and (not log.exists() or not log.stat().st_size):
                time.sleep(15)
    text = report(args.base.resolve(), seeds, args.server)
    if args.out:
        with args.out.open("x") as out:
            out.write(text)
    print(sha256(text.encode()).hexdigest() if args.out else text, flush=True)
