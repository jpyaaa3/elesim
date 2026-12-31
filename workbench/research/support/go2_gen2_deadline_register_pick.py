"""Freeze or enqueue one public lateral foot-selection comparison per reproduced GPU1 seed."""
from argparse import ArgumentParser
from datetime import datetime, timedelta
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from . import go2_gen2_deadline_migration as migration
from . import go2_gen2_deadline_register_rehost as rehost
from .go2_gen2_deadline_register_pulse import (
    DEADLINE, KST, PANELS, digest, p, previous, require, stopped,
)
from .go2_gen2_deadline_register_span import PARENT


ORDER = migration.PICK_JOBS
STAGE_NAME = "v2-frozen1232"
TRIAL = "go2_compound_trial.py"
MOTOR = "go2_robust_control.py"
PHASE = "go2_gen2_phase_worker.py"
MOTOR_PIN = "4b7fe527d42afa540f73fcb9c19897444beae9171929ded5a9f92ac557820674"


def compare(binding, signed):
    """Rebuild 1206's actor-only inventory with its original torque controller."""
    from . import go2_gen2_deadline_lateral_pick as adapter
    number, = [n for n in ORDER if migration.spec(n) == binding["spec"]]
    require(signed["spec"] == migration.spec("1206"+number[4:])
            and signed["reference"] == binding["reference"] == "v2-control1206"+number[4]+"0"
            and len(binding["plans"]) == len(PANELS) and signed["code"] != binding["code"]
            and all(binding[k] == signed[k] for k in ("plans","inputs")), "different 1206 actor panel")
    worker = dict(signed["modules"])
    added = Path(adapter.__file__)
    require(worker.pop("go2_gen2_deadline_swing_pulse.py",None) and worker[MOTOR] != MOTOR_PIN
            and added.name not in worker
            and TRIAL in binding["modules"] and worker[TRIAL] != binding["modules"][TRIAL],
            "wrong 1206 trial or hook")
    worker.update({MOTOR:MOTOR_PIN, TRIAL:binding["modules"][TRIAL],
                   added.name:p.fit.pin(added)})
    require(worker == binding["modules"], "different CTS motor, observer or adapter")


def binding(base, number, prior):
    reference = migration.pick_reference(base,number)
    spec = migration.spec(number)
    score = base/reference/"scores.json"
    score_pin = p.fit.pin(score)
    require(score_pin in (score.parent/"review.ok").read_text().split(), "unverified 1206 score")
    with TemporaryDirectory(prefix="v2-pre1232",dir=base) as temp:
        kit = Path(temp)
        p.fit.store(kit/"request.json",spec)
        p.fit.marks(kit/"files.sha256",[kit/"request.json"])
        p.prepare(kit,p.request(kit))
        cfg,role,src = p.admission(kit)
        template = base/"v2-dev994"/src.name/"worker"
        code = p.compare_code(src,role,template,p.carrier(base,spec["study"]))
        plans = [p.fit.pin(src/"plans"/(name+".json")) for name in PANELS]
        require(plans == role["pins"]["panels"] and len(role["pins"]["rows"]) == 16,
                "changed lateral selection panel")
        job = dict(spec=spec,code=code,plans=plans,inputs=role["inputs"],modules=role["modules"],
                   role=cfg["role"],reference=reference,reference_scores=score_pin,
                   priority=183+ORDER.index(number))
        compare(job,prior["jobs"]["1206"+number[4:]])
        return job


def compare_control(job, control):
    """Check against the original control as well as its actor-only sibling."""
    from . import go2_gen2_deadline_lateral_pick as adapter
    added = Path(adapter.__file__)
    reference = job["reference"].removeprefix("v2-control")
    expected = dict(control["modules"])
    require(reference in ("120610","120620") and control["spec"] == migration.spec(reference)
            and job["spec"]["seed"] == control["spec"]["seed"]
            and job["inputs"] == control["inputs"] and expected[MOTOR] == MOTOR_PIN
            and added.name not in expected and TRIAL in job["modules"] and PHASE in job["modules"]
            and all(expected[k] != job["modules"][k] for k in (TRIAL, PHASE)), "wrong 1206 control")
    # The paired control has two policies. Its actor-only phase binding was
    # checked in compare() against the signed 16-row reference for this seed.
    expected.update({TRIAL:job["modules"][TRIAL], PHASE:job["modules"][PHASE], added.name:p.fit.pin(added)})
    require(expected == job["modules"], "changed 1206 modules outside lateral trial")


def replay(base):
    source = base/"v2-frozen1206/inputs.json"
    require(p.fit.pin(source) == PARENT and p.fit.pin(migration.ENGINE_FILE) == migration.ENGINE_PIN,
            "unknown 1206 or engine")
    prior = p.fit.read(source)
    fixed = dict(public=True,input_only=True,sealed=False,promote=False,draw=p.FRESH_M2,
                 image=migration.bench.IMAGE,engine=migration.bench.ENGINE,engine_loader=migration.ENGINE_PIN)
    require(all(prior[k] == v for k,v in fixed.items()), "wrong 1206 engine or draw")
    jobs = {}
    for number in ORDER:
        jobs[number] = binding(base,number,prior)
        compare_control(jobs[number],prior["jobs"]["1206"+number[4]+"0"])
    return dict(fixed,references={n:j["reference"] for n,j in jobs.items()},jobs=jobs)


def launcher(base,stamp,pin,entry):
    shell = rehost.launcher(base,stamp,pin,entry)
    require(shell.count("v2-frozen1206") == 1, "unexpected rehost launcher")
    shell = shell.replace("v2-frozen1206",STAGE_NAME)
    subprocess.run(["bash","-n"],input=shell,text=True,check=True)
    return shell


def main():
    from . import go2_gen2_deadline_lateral_pick as adapter
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("action",choices=("freeze","check","register"))
    cli.add_argument("--stage")
    cli.add_argument("--inputs")
    args = cli.parse_args()
    root = Path.cwd()
    base,queue = root.parent,root.parent/"v2-deadline968"
    require(root.name == STAGE_NAME and all(Path(m.__file__).resolve().is_relative_to(root)
            for m in (p,migration,migration.bench,rehost,adapter,previous)), "not staged")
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
