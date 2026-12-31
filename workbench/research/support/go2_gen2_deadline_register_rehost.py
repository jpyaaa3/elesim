"""Freeze a public six-job Sim migration, or register the verified bindings on GPU1."""
from argparse import ArgumentParser
from datetime import datetime, timedelta
from hashlib import sha256
import os
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory

from . import go2_gen2_deadline_migration as migration
from . import go2_gen2_deadline_register_swing as swing
from .go2_gen2_deadline_register_pulse import (
    BASELINE_CODE, DEADLINE, KST, PANELS, REFERENCES, digest, p, previous, require, stopped,
)

ORDER = ("120610", "120620", "120611", "120612", "120621", "120622")


def binding(base, number, old_jobs):
    spec = migration.spec(number)
    seed, study = spec["seed"], spec["study"]
    control = spec["roles"] == "controls"
    parent = ("1193" if control else "1206")+number[4]+"0"
    prior = ("1193"+number[4:]) if control else ("1205"+number[4]+str(int(number[5])-1))
    with TemporaryDirectory(prefix="v2-pre1206", dir=base) as temp:
        kit = Path(temp)
        p.fit.store(kit/"request.json", spec)
        p.fit.marks(kit/"files.sha256", [kit/"request.json"])
        p.prepare(kit, p.request(kit))
        cfg, role, source = p.admission(kit)
        code = p.compare_code(source, role, base/"v2-dev994"/source.name/"worker", p.carrier(base,study))
        plans = [p.fit.pin(source/"plans"/(panel+".json")) for panel in PANELS]
        original = base/("v2-control"+prior)
        old = p.fit.read(original/"registration.json")
        require(cfg["role"] == old["role"] == p.fit.pin(original/source.name/"role.json")
                and (code == BASELINE_CODE) == control and old["study"] == study
                and old["seed"] == seed and old["roles"] == spec["roles"]
                and role["pins"]["panels"] == plans and plans == [
                    p.fit.pin(original/source.name/"plans"/(panel+".json")) for panel in PANELS],
                "different roles, cases or worker")
        entry = dict(spec=spec, code=code, plans=plans, modules=role["modules"], inputs=role["inputs"],
                     role=cfg["role"], reference="v2-control"+parent, priority=157+ORDER.index(number))
        if control:
            proofs = p.fit.read(original/"scores.json")["records"]
            require({item["evidence"]["plan"] for rows in proofs.values() for item in rows.values()}
                    == set(plans), "original physical plans changed")
        else:
            require(all(entry[k] == old_jobs[prior][k] for k in ("code","plans","modules","inputs","role")),
                    "changed signed probe")
        return entry


def replay(base):
    path = base/"v2-frozen1205/inputs.json"
    require(p.fit.pin(path) == swing.INPUTS and p.fit.pin(migration.ENGINE_FILE) == migration.ENGINE_PIN,
            "unverified migration inputs")
    prior = p.fit.read(path)
    require(prior["references"] == REFERENCES and prior["draw"] == p.FRESH_M2, "changed M2 draw")
    panels = p.inputs(base, p.PUBLIC_REGRESSION)
    scenes = {r["scene"]: r["name"] for rows in panels.values() for r in rows}
    require(len(scenes) == len(set(scenes.values())) == 16, "incomplete public screen")
    for i in (1, 2):
        swing.reference(base, f"1193{i}0", 226100+i, scenes)
    for number in swing.JOBS:
        job = base/"v2-deadline968"/("v2-control"+number)
        result = p.fit.read(job/"result.json")
        kit = base/job.name
        require(result["state"] == "failed" and result["code"] == 1
                and result["request"] == p.fit.pin(job/"job.json")
                and "No such image: "+migration.bench.PRIOR in (kit/"run.log").read_text()
                and all(not (p.fit.top_of(kit)/("jobs-"+t)).exists()
                        for t in p.fit.read(job/"job.json")["trials"]), "not a pre-acquisition failure")
    return dict(public=True, input_only=True, sealed=False, promote=False, draw=p.FRESH_M2,
                references=REFERENCES, image=migration.bench.IMAGE, engine=migration.bench.ENGINE,
                engine_loader=migration.ENGINE_PIN,
                jobs={n: binding(base,n,prior["jobs"]) for n in ORDER})


def launcher(base, stamp, pin, entry):
    require(all(re.fullmatch("[0-9a-f]{64}", v) for v in (stamp,pin)), "invalid publication")
    shell = swing.launcher(base, stamp, entry)
    require(shell.count("v2-frozen1205") == 1, "unknown GPU1 launcher")
    shell = "export GO2_REHOST_INPUTS="+pin+"\n"+shell.replace("v2-frozen1205", "v2-frozen1206")
    subprocess.run(["bash","-n"], input=shell, text=True, check=True)
    return shell


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("freeze","check","register"))
    cli.add_argument("--stage")
    cli.add_argument("--inputs")
    args = cli.parse_args()
    root = Path.cwd()
    base, queue = root.parent, root.parent/"v2-deadline968"
    require(root.name == "v2-frozen1206" and all(Path(m.__file__).resolve().is_relative_to(root)
            for m in (p, swing, migration, migration.bench, previous)), "not staged")
    stamp = p.fit.pin(root/"stage.sha256")
    require(args.action == "freeze" or args.stage == stamp, "changed stage")
    p.fit.checked(root, "stage.sha256", stamp)
    os.environ["GO2_BOARD"] = "1"
    data = replay(base)
    pin = digest(data)
    plans = [(base/("v2-control"+n), entry["spec"], launcher(base,stamp,pin,entry),
              entry["priority"], entry["reference"]) for n,entry in data["jobs"].items()]
    if args.action == "freeze":
        require(p.fit.store(root/"inputs.json",data) == pin, "unverifiable binding")
        print("STAGE",stamp,"INPUTS",pin,flush=True)
        return
    require(pin == args.inputs == p.fit.pin(root/"inputs.json"), "input publication drift")
    for plan in plans:
        print(plan[0].name,"verified",flush=True)
        if args.action == "register":
            finish = datetime.now(KST)+timedelta(seconds=3960*len(plans),hours=2)
            require(not stopped(queue,1) and finish <= DEADLINE,"scheduler closed or insufficient reserve")
            previous.register(queue,*plan)


if __name__ == "__main__":
    main()
