"""Freeze and submit two exposed, matched reverse-settlement diagnostics to GPU1."""
from argparse import ArgumentParser
from datetime import datetime, timedelta
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from . import go2_gen2_deadline_migration as migration
from . import go2_gen2_deadline_register_rehost as rehost
from . import go2_gen2_deadline_settle_span as span
from .go2_gen2_deadline_register_pulse import (
    BASELINE_CODE, DEADLINE, KST, PANELS, digest, p, previous, require, stopped,
)

PARENT = "75006e442c6dd656edab2bf1b157a66f65104095a9fef079e5a582aa2359bce9"
ORDER = ("121110", "121120")


def compare(binding, control):
    original = control["modules"]
    changed = binding["modules"]
    trial = "go2_compound_trial.py"
    added = Path(span.__file__).name
    require(control["code"] == BASELINE_CODE != binding["code"]
            and control["spec"]["seed"] == binding["spec"]["seed"]
            and control["spec"]["roles"] == binding["spec"]["roles"] == "controls"
            and control["plans"] == binding["plans"] and control["inputs"] == binding["inputs"]
            and set(changed) == set(original) | {added} and added not in original
            and changed[added] == p.fit.pin(Path(span.__file__))
            and {name for name in original if changed[name] != original[name]} == {trial},
            "changed original panel, model or controller outside the settlement hook")


def binding(base, number, prior):
    spec = migration.spec(number)
    reference = migration.span_reference(base, number)
    original = prior["jobs"][reference.removeprefix("v2-control")]
    score = base/reference/"scores.json"
    require(p.fit.pin(score) in (score.parent/"review.ok").read_text().split(),
            "unverified parent score")
    with TemporaryDirectory(prefix="v2-pre1211", dir=base) as temp:
        kit = Path(temp)
        p.fit.store(kit/"request.json", spec)
        p.fit.marks(kit/"files.sha256", [kit/"request.json"])
        p.prepare(kit, p.request(kit))
        cfg, role, src = p.admission(kit)
        code = p.compare_code(src, role, base/"v2-dev994"/src.name/"worker", p.carrier(base,spec["study"]))
        plans = [p.fit.pin(src/"plans"/(name+".json")) for name in PANELS]
        require(plans == role["pins"]["panels"], "panel order changed")
        job = dict(spec=spec, code=code, plans=plans, inputs=role["inputs"], modules=role["modules"],
                   role=cfg["role"], reference=reference, reference_scores=p.fit.pin(score),
                   priority=163+ORDER.index(number))
        compare(job, original)
        return job


def replay(base):
    path = base/"v2-frozen1206/inputs.json"
    require(p.fit.pin(path) == PARENT and p.fit.pin(migration.ENGINE_FILE) == migration.ENGINE_PIN,
            "unknown reference or engine")
    prior = p.fit.read(path)
    require(prior["image"] == migration.bench.IMAGE and prior["engine"] == migration.bench.ENGINE
            and prior["engine_loader"] == migration.ENGINE_PIN and prior["draw"] == p.FRESH_M2,
            "mismatched reference")
    return dict(public=True, input_only=True, sealed=False, promote=False, draw=p.FRESH_M2,
                image=prior["image"], engine=prior["engine"], engine_loader=prior["engine_loader"],
                references={n:migration.SPAN_PARENTS[n][0] for n in ORDER},
                jobs={n:binding(base,n,prior) for n in ORDER})


def launcher(base, stamp, pin, entry):
    shell = rehost.launcher(base, stamp, pin, entry)
    require(shell.count("v2-frozen1206") == 1, "unexpected rehost launcher")
    shell = shell.replace("v2-frozen1206", "v2-frozen1211")
    subprocess.run(["bash", "-n"], input=shell, text=True, check=True)
    return shell


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("freeze", "check", "register"))
    cli.add_argument("--stage")
    cli.add_argument("--inputs")
    args = cli.parse_args()
    root = Path.cwd()
    base, queue = root.parent, root.parent/"v2-deadline968"
    require(root.name == "v2-frozen1211" and all(Path(m.__file__).resolve().is_relative_to(root)
            for m in (p, migration, migration.bench, rehost, span, previous)), "not staged")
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
