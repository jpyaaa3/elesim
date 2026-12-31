"""Freeze, check or enqueue the two public 1200 timing diagnostics on GPU1.

Freeze in v2-frozen1200 and check or register in v2-plan1200. Each seed
depends only on its paired public 1193 reference. No selection or training.
"""
from argparse import ArgumentParser
from datetime import datetime, timedelta
from hashlib import sha256
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from . import go2_gen2_deadline_register_pulse as pulse
from .go2_gen2_deadline_register_pulse import (
    BASELINE_CODE, DEADLINE, KST, PANELS, REFERENCES, V10, digest, p, previous,
    reference, require, stopped,
)


STAGE = "2437abcd2a906b09655fe9e54ffc785cea6995e8e9e4f91136daebb5b759470d"
INPUTS = "e4df213aec14a19f86db833d3b42d142b9df80c4a10a612132fe2112996b9eec"
JOBS = {
    "120010": (226101, "119310", "load-ramp", 151),
    "120020": (226102, "119320", "load-ramp", 152),
}


def binding(base, number, panels, scenes):
    seed, old, study, priority = JOBS[number]
    reference(base, old, seed, scenes)
    groups = {f"control{number}b{i}": panel for i, panel in enumerate(PANELS)}
    spec = dict(board=1, seed=seed, study=study, roles="reference", groups=groups)
    custom = p.carrier(base, study)
    require(custom is not None and custom[1] == (study, set(scenes)), "different ramp scope")
    with TemporaryDirectory(prefix="v2-pre1200", dir=base) as temp:
        kit = Path(temp)
        p.fit.store(kit/"request.json", spec)
        p.fit.marks(kit/"files.sha256", [kit/"request.json"])
        p.prepare(kit, p.request(kit))
        cfg, role, source = p.admission(kit)
        code = p.compare_code(source, role, base/"v2-dev994"/source.name/"worker", custom)
        plans = [p.fit.pin(source/"plans"/(panel+".json")) for panel in PANELS]
        rows = p._ordered_entries(source, role)
        require(code != BASELINE_CODE and role["pins"]["panels"] == plans
                and role["inputs"] == {k: digest(v) for k, v in panels.items()}
                and role["pins"]["rows"] == [digest(r) for r in rows] and len(rows) == 16,
                "different ramp plans or worker")
        for row, case in zip(rows, (r for k in PANELS for r in panels[k]), strict=True):
            require(row["robust"]["sha256"] == V10[seed]
                    and row == dict(case, name="actor-"+case["name"], robust=row["robust"]),
                    "different v10 actor or public case")
        return dict(spec=spec, code=code, inputs=role["inputs"], modules=role["modules"],
                    plans=plans, role=cfg["role"], reference="v2-control"+old, priority=priority)


def replay(base):
    panels = p.inputs(base, p.PUBLIC_REGRESSION)
    require(tuple(panels) == p.PANEL_SETS["load-ramp"] == PANELS
            and all(len(batch) == 8 for batch in panels.values())
            and p.inputs(base, "load-ramp") == panels, "different public ramp draw")
    scenes = {r["scene"]: r["name"] for rows in panels.values() for r in rows}
    require(len(scenes) == len(set(scenes.values())) == 16, "duplicate public M2 input")
    jobs = {n: binding(base, n, panels, scenes) for n in JOBS}
    return dict(public=True, input_only=True, sealed=False, promote=False, draw=p.FRESH_M2,
                references=REFERENCES, jobs=jobs)


def launcher(base, stamp, entry):
    shell = pulse.launcher(base, stamp, entry)
    require(shell.count("v2-frozen1197") == 1, "unrecognized GPU1 launcher")
    shell = shell.replace("v2-frozen1197", "v2-frozen1200")
    subprocess.run(["bash", "-n"], input=shell, text=True, check=True)
    return shell


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "check", "register"))
    action = parser.parse_args().action
    root = Path.cwd()
    base = root.parent
    stage = base/"v2-frozen1200"
    queue = base/"v2-deadline968"
    freeze = action == "freeze"
    sources = (__file__, pulse.__file__, p.__file__, previous.__file__)
    require(root == (stage if freeze else base/"v2-plan1200")
            and all(Path(m).resolve().is_relative_to(root) for m in sources), "wrong 1200 source")
    stamp = p.fit.pin(stage/"stage.sha256")
    require(freeze or stamp == STAGE, "changed 1200 stage")
    p.fit.checked(stage, "stage.sha256", stamp)
    if not freeze:
        p.fit.checked(root, "stage.sha256")
        require(p.fit.pin(stage/"inputs.json") == INPUTS, "changed 1200 input pin")
    os.environ["GO2_BOARD"] = "1"
    data = replay(base)
    plans = []
    for number, entry in data["jobs"].items():
        shell = launcher(base, stamp, entry)
        entry["launcher"] = sha256(shell.encode()).hexdigest()
        plans.append((base/("v2-control"+number), entry["spec"], shell,
                      entry["priority"], entry["reference"]))
    if freeze:
        pin = p.fit.store(stage/"inputs.json", data)
        print("STAGE", stamp, "INPUTS", pin, flush=True)
        return
    require(data == p.fit.read(stage/"inputs.json") and digest(data) == INPUTS,
            "changed 1200 bindings")
    for plan in plans:
        print(plan[0].name, "verified", flush=True)
        if action == "register":
            finish = datetime.now(KST) + timedelta(seconds=3960*len(plans), hours=2)
            require(not stopped(queue, 1) and finish <= DEADLINE, "scheduler closed or insufficient reserve")
            previous.register(queue, *plan)


if __name__ == "__main__":
    main()
