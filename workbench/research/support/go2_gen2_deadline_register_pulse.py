"""Freeze, verify or enqueue the four public 1197 signed pulse comparisons.

Run freeze from v2-frozen1197 after hashing its sources. Run check or register
from v2-plan1197 with the two returned pins. No physical dispatch happens here.
"""
from argparse import ArgumentParser
from datetime import datetime, timedelta
from hashlib import sha256
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from . import go2_gen2_deadline_panels as p
from . import go2_gen2_deadline_register_transfer as previous
from .go2_gen2_deadline_register_fresh import KST
from .go2_gen2_deadline_supervisor import stopped
from .go2_gen2_deadline_training_selection import BASELINE_CODE, V10, digest


STAGE = "2cb5305dd38767a6792667ccab192b47b61b610aa0844eeebbf7e0bca2a4222d"
INPUTS = "bf9be9f7850daf209e4c74518b51db3ec2d0a1dd70195e1c40ed41717eafa5d1"
JOBS = {
    "119710": (226101, "119310", "axis-plus", 147),
    "119711": (226101, "119310", "axis-minus", 148),
    "119720": (226102, "119320", "axis-plus", 149),
    "119721": (226102, "119320", "axis-minus", 150),
}
REFERENCES = {
    "119310": dict(
        job="a5ce073d131a22ce06e9e09924921180e7b973b356914e6dc3bf256f44d201d1",
        review="f930a20704e15b80d153c31edbbb434154f85bfd6e2aba9db56e71d082215e0d",
        scores="bb2163eaf23da1082bbd56283782c8838a49b7f0a0dbe461a3ca11557aa52432",
        comparison="c033ba767a8e33f88ab0afab4fdc373471d555bd63bbc2de36975b5ed5ff0a4f"),
    "119320": dict(
        job="ab80b171e14591206557464abed782bd168bfd2a6a9a0888fcfe69ef906e7417",
        review="aa6c49893a9c72d14042dd4e77dce391b11954d208305c68a14a422a49c38d1d",
        scores="42c944dd621a8de67b2e35d0911067e9fcfa2e63adc433b513120d719d26e07c",
        comparison="d1d37d55a765f0e8c1b096cbece2988a91e1fdb1947f254be7f3dba4c23687ca"),
}
PANELS = ("m2-weak", "m2-new")
DEADLINE = datetime(2026, 12, 31, 14, tzinfo=KST)
require = p.fit.require


def reference(base, number, seed, scenes):
    queue = base/"v2-deadline968"
    kit = base/("v2-control"+number)
    folder = queue/kit.name
    audit = base/"v2-review1193"/(kit.name+".json")
    pins = REFERENCES[number]
    require(p.fit.pin(folder/"job.json") == pins["job"]
            and p.fit.pin(kit/"review.ok") == pins["review"]
            and p.fit.pin(kit/"scores.json") == pins["scores"]
            and p.fit.pin(audit) == pins["comparison"], "changed public 1193 reference")
    previous.verify_reference(base, queue, number, seed, p.PUBLIC_REGRESSION, scenes)
    comparison = p.fit.read(audit)
    require(comparison["name"] == kit.name and comparison["seed"] == seed
            and comparison["review"] == pins["review"] and comparison["public"] is True
            and comparison["promote"] is False and len(comparison["rows"]) == 16
            and {row["scene"] for row in comparison["rows"]} == scenes.keys(),
            "different 1193 paired review")
    scores = p.fit.read(kit/"scores.json")["records"]
    require(all(row["evidence"]["code"] == BASELINE_CODE
                for records in scores.values() for row in records.values()), "wrong 1193 controller")


def binding(base, number, panels, scenes):
    seed, old, study, priority = JOBS[number]
    require(p.PANEL_SETS[study] == PANELS and p.inputs(base, study) == panels,
            "different public pulse draw")
    groups = {f"control{number}b{i}": panel for i, panel in enumerate(PANELS)}
    spec = dict(board=1, seed=seed, study=study, roles="reference", groups=groups)
    custom = p.carrier(base, study)
    require(custom is not None and custom[1] == (study, set(scenes)), "different pulse scope")
    with TemporaryDirectory(prefix="v2-pre1197", dir=base) as temp:
        kit = Path(temp)
        p.fit.store(kit/"request.json", spec)
        p.fit.marks(kit/"files.sha256", [kit/"request.json"])
        p.prepare(kit, p.request(kit))
        cfg, role, source = p.admission(kit)
        code = p.compare_code(source, role, base/"v2-dev994"/source.name/"worker", custom)
        pins = role["pins"]
        plans = [p.fit.pin(source/"plans"/(panel+".json")) for panel in PANELS]
        rows = p._ordered_entries(source, role)
        require(code != BASELINE_CODE and pins["panels"] == plans
                and role["inputs"] == {k: digest(v) for k, v in panels.items()}
                and pins["rows"] == [digest(r) for r in rows] and len(rows) == 16,
                "different pulse plans or worker")
        for row, case in zip(rows, (r for k in PANELS for r in panels[k]), strict=True):
            require(row["robust"]["sha256"] == V10[seed]
                    and row == dict(case, name="actor-"+case["name"], robust=row["robust"]),
                    "different v10 actor or public case")
        return dict(spec=spec, code=code, inputs=role["inputs"], modules=role["modules"],
                    plans=plans, role=cfg["role"], reference="v2-control"+old, priority=priority)


def replay(base):
    panels = p.inputs(base, p.PUBLIC_REGRESSION)
    require(tuple(panels) == PANELS and all(len(batch) == 8 for batch in panels.values()),
            "incomplete public M2 panels")
    scenes = {r["scene"]: r["name"] for rows in panels.values() for r in rows}
    require(len(scenes) == len(set(scenes.values())) == 16, "duplicate public M2 input")
    for seed, number in ((226101, "119310"), (226102, "119320")):
        reference(base, number, seed, scenes)
    jobs = {n: binding(base, n, panels, scenes) for n in JOBS}
    for plus, minus in (("119710", "119711"), ("119720", "119721")):
        require(jobs[plus]["plans"] == jobs[minus]["plans"]
                and jobs[plus]["code"] != jobs[minus]["code"], "unmatched sign comparison")
    return dict(public=True, input_only=True, sealed=False, promote=False, draw=p.FRESH_M2,
                references=REFERENCES, jobs=jobs)


def launcher(base, stamp, entry):
    shell = previous.launcher(base, base/"v2-deadline968", entry["spec"]["groups"])
    for old, new in (("v2-frozen1175", "v2-frozen1197"), (previous.STAGE, stamp)):
        require(shell.count(old) == 1, "unrecognized GPU1 launcher")
        shell = shell.replace(old, new)
    subprocess.run(["bash", "-n"], input=shell, text=True, check=True)
    return shell


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "check", "register"))
    action = parser.parse_args().action
    root = Path.cwd()
    base = root.parent
    stage = base/"v2-frozen1197"
    queue = base/"v2-deadline968"
    freeze = action == "freeze"
    require(root == (stage if freeze else base/"v2-plan1197")
            and all(Path(m).resolve().is_relative_to(root) for m in (__file__, p.__file__, previous.__file__)),
            "wrong 1197 source")
    stamp = p.fit.pin(stage/"stage.sha256")
    require(freeze or stamp == STAGE, "changed 1197 stage")
    p.fit.checked(stage, "stage.sha256", stamp)
    if not freeze:
        p.fit.checked(root, "stage.sha256")
        require(p.fit.pin(stage/"inputs.json") == INPUTS, "changed 1197 input pin")
    os.environ["GO2_BOARD"] = "1"
    data = replay(base)
    plans = []
    for number, entry in data["jobs"].items():
        shell = launcher(base, stamp, entry)
        entry["launcher"] = sha256(shell.encode()).hexdigest()
        plans.append((base/("v2-control"+number), entry["spec"], shell, entry["priority"], entry["reference"]))
    if freeze:
        pin = p.fit.store(stage/"inputs.json", data)
        print("STAGE", stamp, "INPUTS", pin, flush=True)
        return
    require(data == p.fit.read(stage/"inputs.json") and digest(data) == INPUTS, "changed 1197 bindings")
    for plan in plans:
        print(plan[0].name, "verified", flush=True)
        if action == "register":
            finish = datetime.now(KST) + timedelta(seconds=3960*len(plans), hours=2)
            require(not stopped(queue, 1) and finish <= DEADLINE, "scheduler closed or insufficient reserve")
            previous.register(queue, *plan)


if __name__ == "__main__":
    main()
