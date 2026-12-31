"""Register original v10/off regression of the already rejected public draw."""
from argparse import ArgumentParser
from datetime import datetime, timedelta
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from . import go2_gen2_deadline_panels as p
from . import go2_gen2_deadline_register_transfer as previous
from .go2_gen2_deadline_register_fresh import KST
from .go2_gen2_deadline_supervisor import stopped
from .go2_gen2_deadline_training_selection import BASELINE_CODE


STAGE = "a265082a5aad167b13d5f119cf093cf94f6a361711892bee8c6238e2ea77e020"
INPUTS = "9a1ba39250f5c6cf0e0ce0bb48fed14b571e7217814154d0123e68c790016108"
JOBS = {"10": (226101, 145), "20": (226102, 146)}


def plan(base, suffix):
    stage = base / "v2-frozen1193"
    queue = base / "v2-deadline968"
    p.fit.checked(stage, "stage.sha256", STAGE)
    p.fit.require(p.fit.pin(stage/"inputs.json") == INPUTS, "different regression")
    data = p.fit.read(stage/"inputs.json")
    seed, priority = JOBS[suffix]
    stem = "control1193" + suffix
    groups = {f"{stem}b{i}": panel for i, panel in enumerate(p.PANEL_SETS[p.PUBLIC_REGRESSION])}
    spec = dict(board=1, groups=groups, roles="controls", study=p.PUBLIC_REGRESSION, seed=seed)
    entry = data["seeds"][str(seed)]
    p.fit.require(data["draw"] == p.FRESH_M2 and data["input_only"] is True and not data["sealed"]
                  and not data["promote"] and entry["spec"] == spec and entry["code"] == BASELINE_CODE,
                  "wrong regression or controller")
    with TemporaryDirectory(prefix="v2-pre1193", dir=base) as tmp:
        temp = Path(tmp)
        p.fit.store(temp/"request.json", spec)
        p.fit.marks(temp/"files.sha256", [temp/"request.json"])
        p.prepare(temp, p.request(temp))
        cfg, role, source = p.admission(temp)
        p.fit.require(cfg["role"] == entry["role"] and role["inputs"] == entry["inputs"]
                      and len(role["pins"]["rows"]) == 32 and role["pins"]["panels"] == entry["plans"]
                      and p.compare_code(source, role, base/"v2-dev994"/source.name/"worker", None)
                      == BASELINE_CODE, "different original controls")
    launcher = previous.launcher(base, queue, groups)
    for a, b in (("v2-frozen1175", stage.name), (previous.STAGE, STAGE)):
        p.fit.require(launcher.count(a) == 1, "changed launcher")
        launcher = launcher.replace(a, b)
    subprocess.run(["bash", "-n"], input=launcher, text=True, check=True)
    return base/("v2-"+stem), spec, launcher, priority, "v2-control118910"


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("check", "register"))
    args = parser.parse_args()
    root = Path.cwd()
    p.fit.require(root.name == "v2-plan1193" and Path(p.__file__).is_relative_to(root), "wrong source")
    p.fit.checked(root, "stage.sha256")
    os.environ["GO2_BOARD"] = "1"
    queue = root.parent/"v2-deadline968"
    jobs = [plan(root.parent, suffix) for suffix in JOBS]
    for job in jobs:
        print(job[0].name, "verified regression binding", flush=True)
        if args.action == "register":
            finish = datetime.now(KST) + timedelta(seconds=3960*len(jobs), hours=2)
            p.fit.require(not stopped(queue, 1) and finish <= datetime(2026, 12, 31, 14, tzinfo=KST),
                          "scheduler closed or insufficient retention time")
            previous.register(queue, *job)


if __name__ == "__main__":
    main()
