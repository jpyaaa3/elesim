"""Bind the signed support moment study to reproduced public 1206 controls on GPU1."""
from argparse import ArgumentParser
from datetime import datetime, timedelta
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from . import go2_gen2_deadline_migration as migration
from . import go2_gen2_deadline_register_rehost as rehost
from . import go2_gen2_deadline_swing_pulse as hook
from .go2_gen2_deadline_register_pulse import (
    DEADLINE, KST, PANELS, digest, p, previous, require, stopped,
)
from .go2_gen2_deadline_register_span import PARENT


ORDER = migration.MOMENT_JOBS
STAGE_NAME = "v2-frozen1233"


def compare(binding, signed):
    """Only the trial's hook and its new module may differ from signed 1206."""
    from . import go2_gen2_deadline_support_moment as adapter
    require(adapter.SIGNS == {"moment-damp": 1, "moment-reverse": -1}, "wrong support moment signs")
    number, = [n for n in ORDER if migration.spec(n) == binding["spec"]]
    require(signed["spec"] == migration.spec("1206"+number[4:])
            and signed["reference"] == binding["reference"] == "v2-control1206"+number[4]+"0"
            and len(binding["plans"]) == len(PANELS)
            and all(binding[key] == signed[key] for key in ("plans", "inputs"))
            and signed["code"] != binding["code"], "different 1206 signed panel or actor")
    worker = dict(signed["modules"])
    trial = "go2_compound_trial.py"
    added, shared = Path(adapter.__file__), Path(hook.__file__)
    require(added.name not in worker and worker[shared.name] == p.fit.pin(shared)
            and worker[trial] != binding["modules"][trial], "different signed worker hook")
    worker.update({added.name: p.fit.pin(added), trial: binding["modules"][trial]})
    require(worker == binding["modules"], "unregistered worker change")


def binding(base, number, prior):
    reference = migration.moment_reference(base, number)
    spec = migration.spec(number)
    score = base/reference/"scores.json"
    score_pin = p.fit.pin(score)
    require(score_pin in (score.parent/"review.ok").read_text().split(), "unverified 1206 score")
    with TemporaryDirectory(prefix="v2-pre1233",dir=base) as temp:
        kit = Path(temp)
        p.fit.store(kit/"request.json", spec)
        p.fit.marks(kit/"files.sha256", [kit/"request.json"])
        p.prepare(kit,p.request(kit))
        cfg, role, src = p.admission(kit)
        template = base/"v2-dev994"/src.name/"worker"
        code = p.compare_code(src,role,template,p.carrier(base,spec["study"]))
        plans = [p.fit.pin(src/"plans"/(name+".json")) for name in PANELS]
        require(plans == role["pins"]["panels"] and len(role["pins"]["rows"]) == 16,
                "changed support moment panel")
        job = dict(spec=spec,code=code,plans=plans,inputs=role["inputs"],modules=role["modules"],
                   role=cfg["role"],reference=reference,reference_scores=score_pin,
                   priority=185+ORDER.index(number))
        compare(job,prior["jobs"]["1206"+number[4:]])
        return job


def replay(base):
    path = base/"v2-frozen1206/inputs.json"
    require(p.fit.pin(path) == PARENT and p.fit.pin(migration.ENGINE_FILE) == migration.ENGINE_PIN,
            "unknown reference or engine")
    prior = p.fit.read(path)
    fixed = dict(public=True,input_only=True,sealed=False,promote=False,draw=p.FRESH_M2,
                 image=migration.bench.IMAGE,engine=migration.bench.ENGINE,engine_loader=migration.ENGINE_PIN)
    require(all(prior[key] == value for key,value in fixed.items()), "different 1206 reference")
    jobs = {n:binding(base,n,prior) for n in ORDER}
    for positive,negative in (ORDER[:2],ORDER[2:]):
        a,b = jobs[positive],jobs[negative]
        require(a["code"] != b["code"] and all(a[k] == b[k] for k in
                ("reference","reference_scores","plans","inputs")), "unmatched moment signs")
    return dict(fixed,references={n:j["reference"] for n,j in jobs.items()},jobs=jobs)


def launcher(base, stamp, pin, entry):
    shell = rehost.launcher(base,stamp,pin,entry)
    require(shell.count("v2-frozen1206") == 1, "unexpected rehost launcher")
    shell = shell.replace("v2-frozen1206",STAGE_NAME)
    subprocess.run(["bash","-n"],input=shell,text=True,check=True)
    return shell


def main():
    from . import go2_gen2_deadline_support_moment as adapter
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("action",choices=("freeze","check","register"))
    cli.add_argument("--stage")
    cli.add_argument("--inputs")
    args = cli.parse_args()
    root = Path.cwd()
    base,queue = root.parent,root.parent/"v2-deadline968"
    require(root.name == STAGE_NAME and all(Path(m.__file__).resolve().is_relative_to(root)
            for m in (p,migration,migration.bench,rehost,adapter,hook,previous)), "not staged")
    stamp = p.fit.pin(root/"stage.sha256")
    require(args.action == "freeze" or args.stage == stamp, "changed stage")
    p.fit.checked(root,"stage.sha256",stamp)
    os.environ["GO2_BOARD"] = "1"
    data = replay(base)
    pin = digest(data)
    plans = [(base/("v2-control"+n), j["spec"], launcher(base,stamp,pin,j),j["priority"],j["reference"])
             for n,j in data["jobs"].items()]
    if args.action == "freeze":
        require(p.fit.store(root/"inputs.json",data) == pin, "binding drift")
        print("STAGE",stamp,"INPUTS",pin,flush=True)
        return
    require(pin == args.inputs == p.fit.pin(root/"inputs.json"), "different registration")
    for plan in plans:
        print(plan[0].name,"verified",flush=True)
        if args.action == "register":
            finish = datetime.now(KST)+timedelta(seconds=3960*len(plans),hours=2)
            require(not stopped(queue,1) and finish <= DEADLINE, "scheduler closed or insufficient reserve")
            previous.register(queue,*plan)


if __name__ == "__main__":
    main()
