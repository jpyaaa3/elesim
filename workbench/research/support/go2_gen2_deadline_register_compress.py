"""Freeze and enqueue the two signs of the public support compression probe for each GPU1 seed."""
from argparse import ArgumentParser
from datetime import datetime, timedelta
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from . import go2_gen2_deadline_migration as migration
from . import go2_gen2_deadline_register_rehost as rehost
from . import go2_gen2_deadline_swing_pulse as swing
from .go2_gen2_deadline_register_pulse import (
    DEADLINE, KST, PANELS, digest, p, previous, require, stopped,
)
from .go2_gen2_deadline_register_span import PARENT


ORDER = migration.COMPRESS_JOBS


def compare(binding, signed):
    """Keep the signed 1206 job's exact actor-only panel and phase-worker bytes."""
    from . import go2_gen2_deadline_compress as compress
    original, changed = signed["modules"], binding["modules"]
    added = Path(compress.__file__).name
    shared = Path(swing.__file__).name
    spec = binding["spec"]
    number, = [n for n in ORDER if spec == migration.spec(n)]
    require(signed["spec"] == migration.spec("1206"+number[4:])
            and signed["reference"] == binding["reference"] == "v2-control1206"+number[4]+"0"
            and signed["code"] != binding["code"] and signed["plans"] == binding["plans"]
            and signed["inputs"] == binding["inputs"] and len(binding["plans"]) == 2
            and set(changed) == set(original) | {added} and added not in original
            and changed[added] == p.fit.pin(Path(compress.__file__))
            and changed[shared] == p.fit.pin(Path(swing.__file__))
            and {name for name in original if changed[name] != original[name]}
            == {"go2_compound_trial.py"},
            "different 1206 signed panel, controller, actor or phase worker")


def binding(base, number, prior):
    spec = migration.spec(number)
    reference = migration.compress_reference(base, number)
    signed = prior["jobs"]["1206"+number[4:]]
    score = base/reference/"scores.json"
    require(p.fit.pin(score) in (score.parent/"review.ok").read_text().split(),
            "unverified 1206 control score")
    with TemporaryDirectory(prefix="v2-pre1218", dir=base) as temp:
        kit = Path(temp)
        p.fit.store(kit/"request.json", spec)
        p.fit.marks(kit/"files.sha256", [kit/"request.json"])
        p.prepare(kit, p.request(kit))
        cfg, role, src = p.admission(kit)
        code = p.compare_code(src, role, base/"v2-dev994"/src.name/"worker", p.carrier(base,spec["study"]))
        plans = [p.fit.pin(src/"plans"/(name+".json")) for name in PANELS]
        require(plans == role["pins"]["panels"] and len(role["pins"]["rows"]) == 16,
                "changed public support compression panel")
        job = dict(spec=spec, code=code, plans=plans, inputs=role["inputs"], modules=role["modules"],
                   role=cfg["role"], reference=reference, reference_scores=p.fit.pin(score),
                   priority=169+ORDER.index(number))
        compare(job, signed)
        return job


def replay(base):
    path = base/"v2-frozen1206/inputs.json"
    require(p.fit.pin(path) == PARENT and p.fit.pin(migration.ENGINE_FILE) == migration.ENGINE_PIN,
            "unknown reference or engine")
    prior = p.fit.read(path)
    require(prior["image"] == migration.bench.IMAGE and prior["engine"] == migration.bench.ENGINE
            and prior["engine_loader"] == migration.ENGINE_PIN and prior["draw"] == p.FRESH_M2,
            "mismatched 1206 reference")
    jobs = {n:binding(base,n,prior) for n in ORDER}
    for a,b in (ORDER[:2],ORDER[2:]):
        require(jobs[a]["code"] != jobs[b]["code"]
                and all(jobs[a][k] == jobs[b][k] for k in ("reference","reference_scores","plans","inputs")),
                "unmatched support compression signs")
    return dict(public=True, input_only=True, sealed=False, promote=False, draw=p.FRESH_M2,
                image=prior["image"], engine=prior["engine"], engine_loader=prior["engine_loader"],
                references={n:job["reference"] for n,job in jobs.items()}, jobs=jobs)


def launcher(base, stamp, pin, entry):
    shell = rehost.launcher(base, stamp, pin, entry)
    require(shell.count("v2-frozen1206") == 1, "unexpected rehost launcher")
    shell = shell.replace("v2-frozen1206", "v2-frozen1218")
    subprocess.run(["bash", "-n"], input=shell, text=True, check=True)
    return shell


def main():
    from . import go2_gen2_deadline_compress as compress
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("freeze", "check", "register"))
    cli.add_argument("--stage")
    cli.add_argument("--inputs")
    args = cli.parse_args()
    root = Path.cwd()
    base, queue = root.parent, root.parent/"v2-deadline968"
    require(root.name == "v2-frozen1218" and all(Path(m.__file__).resolve().is_relative_to(root)
            for m in (p, migration, migration.bench, rehost, compress, swing, previous)), "not staged")
    stamp = p.fit.pin(root/"stage.sha256")
    require(args.action == "freeze" or args.stage == stamp, "changed stage")
    p.fit.checked(root, "stage.sha256", stamp)
    os.environ["GO2_BOARD"] = "1"
    data = replay(base)
    pin = digest(data)
    plans = [(base/("v2-control"+n), item["spec"], launcher(base,stamp,pin,item),
              item["priority"], item["reference"]) for n,item in data["jobs"].items()]
    if args.action == "freeze":
        require(p.fit.store(root/"inputs.json", data) == pin, "binding drift")
        print("STAGE", stamp, "INPUTS", pin, flush=True)
        return
    require(pin == args.inputs == p.fit.pin(root/"inputs.json"), "different registration")
    for plan in plans:
        print(plan[0].name, "verified", flush=True)
        if args.action == "register":
            finish = datetime.now(KST)+timedelta(seconds=3960*len(plans),hours=2)
            require(not stopped(queue,1) and finish <= DEADLINE, "scheduler closed or insufficient reserve")
            previous.register(queue,*plan)


if __name__ == "__main__":
    main()
