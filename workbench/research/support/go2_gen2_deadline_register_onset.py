"""Freeze or enqueue one public CTS onset comparison per reproduced GPU1 seed."""
from argparse import ArgumentParser
from datetime import datetime, timedelta
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from . import go2_gen2_deadline_load_ramp as ramp
from . import go2_gen2_deadline_migration as migration
from . import go2_gen2_deadline_register_rehost as rehost
from .go2_gen2_deadline_register_pulse import (
    DEADLINE, KST, PANELS, digest, p, previous, require, stopped,
)
from .go2_gen2_deadline_register_ramp import INPUTS as RAMP_INPUTS
from .go2_gen2_deadline_register_span import PARENT


ORDER = migration.ONSET_JOBS
STAGE_NAME = "v2-frozen1227"
TRIAL = "go2_compound_trial.py"
MOTOR = "go2_robust_control.py"
MOTOR_PIN = "4b7fe527d42afa540f73fcb9c19897444beae9171929ded5a9f92ac557820674"


def compare(binding, signed):
    """Rebuild 1206's actor-only inventory with its original torque controller."""
    from . import go2_gen2_deadline_onset as adapter
    number, = [n for n in ORDER if migration.spec(n) == binding["spec"]]
    require(signed["spec"] == migration.spec("1206"+number[4:])
            and signed["reference"] == binding["reference"] == "v2-control1206"+number[4]+"0"
            and len(binding["plans"]) == len(PANELS) and signed["code"] != binding["code"]
            and all(binding[k] == signed[k] for k in ("plans","inputs")), "different 1206 actor panel")
    worker = dict(signed["modules"])
    added, shared = Path(adapter.__file__), Path(ramp.__file__)
    require(worker.pop("go2_gen2_deadline_swing_pulse.py",None) and worker[MOTOR] != MOTOR_PIN
            and not ({added.name,shared.name} & worker.keys())
            and TRIAL in binding["modules"] and worker[TRIAL] != binding["modules"][TRIAL],
            "wrong 1206 trial or hook")
    worker.update({MOTOR:MOTOR_PIN, TRIAL:binding["modules"][TRIAL],
                   added.name:p.fit.pin(added), shared.name:p.fit.pin(shared)})
    require(worker == binding["modules"], "different CTS motor, observer or adapter")


def binding(base, number, prior):
    reference = migration.onset_reference(base,number)
    spec = migration.spec(number)
    score = base/reference/"scores.json"
    score_pin = p.fit.pin(score)
    require(score_pin in (score.parent/"review.ok").read_text().split(), "unverified 1206 score")
    with TemporaryDirectory(prefix="v2-pre1227",dir=base) as temp:
        kit = Path(temp)
        p.fit.store(kit/"request.json",spec)
        p.fit.marks(kit/"files.sha256",[kit/"request.json"])
        p.prepare(kit,p.request(kit))
        cfg,role,src = p.admission(kit)
        template = base/"v2-dev994"/src.name/"worker"
        code = p.compare_code(src,role,template,p.carrier(base,spec["study"]))
        plans = [p.fit.pin(src/"plans"/(name+".json")) for name in PANELS]
        require(plans == role["pins"]["panels"] and len(role["pins"]["rows"]) == 16,
                "changed first ramp panel")
        job = dict(spec=spec,code=code,plans=plans,inputs=role["inputs"],modules=role["modules"],
                   role=cfg["role"],reference=reference,reference_scores=score_pin,
                   priority=177+ORDER.index(number))
        compare(job,prior["jobs"]["1206"+number[4:]])
        return job


def compare_ramp(job, old):
    """Compare against 1200 directly as an independent check on the restored modules."""
    from . import go2_gen2_deadline_onset as adapter
    modules = dict(job["modules"])
    added = Path(adapter.__file__)
    require(modules.pop(added.name,None) == p.fit.pin(added)
            and modules.get(TRIAL) and modules[TRIAL] != old["modules"][TRIAL]
            and old["spec"]["seed"] == job["spec"]["seed"] and old["spec"]["study"] == "load-ramp"
            and all(old[k] == job[k] for k in ("inputs","plans")), "different 1200 public panel")
    modules[TRIAL] = old["modules"][TRIAL]
    require(modules == old["modules"], "changed original 1200 code outside trial")


def replay(base):
    source, old = (base/f"v2-frozen{v}/inputs.json" for v in ("1206","1200"))
    require(p.fit.pin(source) == PARENT and p.fit.pin(old) == RAMP_INPUTS
            and p.fit.pin(migration.ENGINE_FILE) == migration.ENGINE_PIN,"unknown 1206, 1200 or engine")
    prior, original = p.fit.read(source),p.fit.read(old)
    fixed = dict(public=True,input_only=True,sealed=False,promote=False,draw=p.FRESH_M2)
    require(all(original[k] == v for k,v in fixed.items()), "wrong 1200 reference")
    fixed.update(image=migration.bench.IMAGE,engine=migration.bench.ENGINE,engine_loader=migration.ENGINE_PIN)
    require(all(prior[k] == v for k,v in fixed.items()), "wrong 1206 engine or draw")
    jobs = {}
    for number in ORDER:
        seed = number[4]
        require(prior["jobs"]["1206"+seed+"0"]["modules"][MOTOR] == MOTOR_PIN, "wrong original motor")
        jobs[number] = binding(base,number,prior)
        compare_ramp(jobs[number],original["jobs"]["1200"+seed+"0"])
    return dict(fixed,references={n:j["reference"] for n,j in jobs.items()},jobs=jobs)


def launcher(base,stamp,pin,entry):
    shell = rehost.launcher(base,stamp,pin,entry)
    require(shell.count("v2-frozen1206") == 1, "unexpected rehost launcher")
    shell = shell.replace("v2-frozen1206",STAGE_NAME)
    subprocess.run(["bash","-n"],input=shell,text=True,check=True)
    return shell


def main():
    from . import go2_gen2_deadline_onset as adapter
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("action",choices=("freeze","check","register"))
    cli.add_argument("--stage")
    cli.add_argument("--inputs")
    args = cli.parse_args()
    root = Path.cwd()
    base,queue = root.parent,root.parent/"v2-deadline968"
    require(root.name == STAGE_NAME and all(Path(m.__file__).resolve().is_relative_to(root)
            for m in (p,migration,migration.bench,rehost,adapter,ramp,previous)), "not staged")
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
