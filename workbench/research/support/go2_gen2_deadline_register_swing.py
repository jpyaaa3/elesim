"""Freeze, check or register the public 1205 signed swing probe on GPU1.

Freeze from v2-frozen1205. Check or register from v2-plan1205 after pinning
the stage and inputs. Each sign depends only on its seed's 1193 reference.
"""
from argparse import ArgumentParser
from datetime import datetime, timedelta
from hashlib import sha256
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from . import go2_gen2_deadline_register_ramp as ramp
from .go2_gen2_deadline_register_pulse import (
    BASELINE_CODE, DEADLINE, KST, PANELS, REFERENCES, V10, digest, p, previous,
    reference, require, stopped,
)


STAGE = "5d95445bd619dfa4d3bf130289e21cd6bcd7d53bbcc4b271692b43dc5714dca3"
INPUTS = "4ae71a71f52f16e1b076c20e17ddfbe31771942dfa7b6aab0e9373d7671652e5"
JOBS = {
    "120510": (226101, "119310", "swing-plus", 153),
    "120511": (226101, "119310", "swing-minus", 154),
    "120520": (226102, "119320", "swing-plus", 155),
    "120521": (226102, "119320", "swing-minus", 156),
}


def binding(base, number, panels, scenes):
    seed, old, study, priority = JOBS[number]
    require(p.PANEL_SETS[study] == PANELS and p.inputs(base, study) == panels,
            "different public swing draw")
    groups = {f"control{number}b{i}": panel for i, panel in enumerate(PANELS)}
    spec = dict(board=1, seed=seed, study=study, roles="reference", groups=groups)
    custom = p.carrier(base, study)
    require(custom is not None and custom[1] == (study, set(scenes)), "different swing scope")
    with TemporaryDirectory(prefix="v2-pre1205", dir=base) as temp:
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
                "different swing plans or worker")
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
    jobs = {}
    for positive, negative in (("120510", "120511"), ("120520", "120521")):
        seed, old, _, _ = JOBS[positive]
        reference(base, old, seed, scenes)
        plus = jobs[positive] = binding(base, positive, panels, scenes)
        minus = jobs[negative] = binding(base, negative, panels, scenes)
        require(plus["spec"]["seed"] == minus["spec"]["seed"]
                and plus["reference"] == minus["reference"]
                and plus["inputs"] == minus["inputs"] and plus["plans"] == minus["plans"]
                and plus["code"] != minus["code"], "unmatched swing comparison")
    return dict(public=True, input_only=True, sealed=False, promote=False, draw=p.FRESH_M2,
                references=REFERENCES, jobs=jobs)


def launcher(base, stamp, entry):
    shell = ramp.launcher(base, stamp, entry)
    require(shell.count("v2-frozen1200") == 1, "unrecognized GPU1 launcher")
    shell = shell.replace("v2-frozen1200", "v2-frozen1205")
    subprocess.run(["bash", "-n"], input=shell, text=True, check=True)
    return shell


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "check", "register"))
    action = parser.parse_args().action
    root = Path.cwd()
    base = root.parent
    stage = base/"v2-frozen1205"
    queue = base/"v2-deadline968"
    freeze = action == "freeze"
    sources = (__file__, ramp.__file__, ramp.pulse.__file__, p.__file__, previous.__file__)
    require(root == (stage if freeze else base/"v2-plan1205")
            and all(Path(m).resolve().is_relative_to(root) for m in sources), "wrong 1205 source")
    stamp = p.fit.pin(stage/"stage.sha256")
    require(freeze or stamp == STAGE, "changed 1205 stage")
    p.fit.checked(stage, "stage.sha256", stamp)
    if not freeze:
        p.fit.checked(root, "stage.sha256")
        require(p.fit.pin(stage/"inputs.json") == INPUTS, "changed 1205 input pin")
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
            "changed 1205 bindings")
    for plan in plans:
        print(plan[0].name, "verified", flush=True)
        if action == "register":
            finish = datetime.now(KST) + timedelta(seconds=3960*len(plans), hours=2)
            require(not stopped(queue, 1) and finish <= DEADLINE, "scheduler closed or insufficient reserve")
            previous.register(queue, *plan)


if __name__ == "__main__":
    main()
