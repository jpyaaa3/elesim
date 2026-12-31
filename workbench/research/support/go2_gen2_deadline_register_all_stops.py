"""Admit only a non-regressing public transfer to continuous GPU1 trials."""
from argparse import ArgumentParser
from datetime import datetime, timedelta, timezone
import os
from pathlib import Path
import subprocess
import sys

from workbench.research.support import go2_gen2_deadline_panels as panels

if __package__:
    from ..analysis import go2_gen2_deadline_transfer_pairs as pairs
else:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
    import go2_gen2_deadline_transfer_pairs as pairs

STAGE = "203b8fcf545b39702b3b7aaa295203d724dacb1207132abc4a1708e5b6b9b7c2"
INPUTS = "b6cb4b64bca71697a7d1ed9e03201f9894d9ab8bd7895dcaa4091459ab2cb9bd"
STUDY = "transfer-m2impact"
JOBS = {"10": (226101, "103610", "103611", 137), "20": (226102, "113410", "113411", 138)}
KST = timezone(timedelta(hours=9))


def eligible(reviews):
    if set(reviews) != set(pairs.JOBS):
        return False
    gains = {226101: 0, 226102: 0}
    for name, review in reviews.items():
        ref, seed, panel = pairs.JOBS[name]
        if (review["name"] != name or review["reference"] != ref or review["seed"] != seed
                or review["study"] != "transfer-" + panel or review["state"] != "compared"
                or review["promote"] is not False):
            return False
        for role in ("parent", "off"):
            row = review["summary"][role]
            if (row["pairs"] != 16 or row["new_faults"]
                    or any(row["lost"][key] for key in ("passed", "balance", "stand", "command"))):
                return False
        gains[seed] += review["summary"]["parent"]["recovered"]["passed"]
    return min(gains.values()) > 0


def gate(base):
    reviews = {}
    for name in pairs.JOBS:
        audit = pairs.review(base, name)
        panels.fit.require(audit == pairs.read(base/"v2-review1175"/(name + ".json")),
                           "changed 1175 comparison")
        reviews[name] = audit
    panels.fit.require(eligible(reviews), "1175 expansion stopped")


def plan(stage, suffix, prior):
    from workbench.research.analysis.go2_gen2_deadline_plant_parity import inspect

    base = stage.parent
    queue = base/"v2-deadline968"
    seed, m2, impact, priority = JOBS[suffix]
    data = pairs.read(stage/"inputs.json", INPUTS)
    panels.fit.require(data["study"] == STUDY and data["input_only"]
                       and not data["promote"] and not data["physical_parity"]
                       and inspect(base, seed, m2, impact, STUDY) == data["seeds"][str(seed)],
                       "different physical plan")
    stem = "control1181"+suffix
    groups = {f"{stem}b{i}": panel for i, panel in enumerate(panels.PANEL_SETS[STUDY])}
    spec = dict(board=1, seed=seed, study=STUDY, roles="controls", groups=groups)
    launcher = prior.launcher(base, queue, groups)
    for old, new in (("v2-frozen1175", stage.name), (prior.STAGE, STAGE)):
        panels.fit.require(launcher.count(old) == 1, "unrecognized launcher binding")
        launcher = launcher.replace(old, new)
    subprocess.run(["bash", "-n"], input=launcher, text=True, check=True)
    return base/("v2-"+stem), spec, launcher, priority, "v2-control1175"+suffix


def main():
    from workbench.research.support import go2_gen2_deadline_register_transfer as prior

    parser = ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("check", "register"))
    parser.add_argument("--suffix", choices=tuple(JOBS))
    args = parser.parse_args()
    stage = Path.cwd()
    panels.fit.require(stage.name == "v2-frozen1181"
                       and all(Path(x.__file__).resolve().is_relative_to(stage)
                               for x in (panels, prior)), "wrong frozen sources")
    panels.fit.checked(stage, "stage.sha256", STAGE)
    os.environ["GO2_BOARD"] = "1"
    if args.action == "register":
        if not args.suffix:
            parser.error("one suffix required per registration")
        gate(stage.parent)
    for suffix in (args.suffix,) if args.suffix else JOBS:
        registration = plan(stage, suffix, prior)
        if args.action == "register":
            # Reserve 34 min of pending independent taper panels and 30 min
            # for this paired study, plus the full validation and archive time.
            latest = datetime(2026, 12, 31, 14, tzinfo=KST) - timedelta(hours=22, minutes=23)
            panels.fit.require(datetime.now(KST) < latest, "insufficient validation time")
            prior.register(stage.parent/"v2-deadline968", *registration)
        print(args.action, registration[0].name, flush=True)


if __name__ == "__main__":
    main()
