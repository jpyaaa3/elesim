"""Gate the unused public M2 draw on both physical 1186 comparisons.

The two scheduled GPU1 jobs run through the existing supervisor. This process
can only admit a reference candidate, never a training run or qualification.
"""
from argparse import ArgumentParser
from datetime import datetime, timedelta
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from ..analysis import go2_gen2_deadline_fresh_report as report
from ..analysis import go2_gen2_deadline_late_pairs as late
from . import go2_gen2_deadline_panels as panels
from . import go2_gen2_deadline_register_fresh as fresh
from . import go2_gen2_deadline_register_transfer as prior
from .go2_gen2_deadline_supervisor import stopped


STAGE = "cc70c20d2862eff82420e608e8385eb22f9134fa07d50e5829bc43c47a10ff37"
INPUTS = "9e5f158dccc4ead11af6bece09f9ccfd2ee699bfd0da0e3699994636ad5bec53"
JOBS = {"10": (226101, 143), "20": (226102, 144)}
STUDY = "screen1189"
# Only applicable AFTER all four original assembly comparisons were verified
# for this very same controller, with both checkpoints and ablations.
LIMIT = fresh.LATEST + timedelta(seconds=5628)
require = panels.fit.require


def no_prior_draw(base):
    field = base.parent / "go2-gen2-v2-field413"
    for suffix in JOBS:
        stem = "control1182" + suffix
        paths = [base / ("v2-" + stem), base / "v2-deadline968" / ("v2-" + stem)]
        paths += [field / f"{prefix}{stem}b{i}" for prefix in ("", "jobs-") for i in range(2)]
        require(not any(path.exists() or path.is_symlink() for path in paths), "1182 already exposed")
    panels.fit.checked(base / "v2-draw1182", "draw.sha256", fresh.DRAW)


def eligible(reviews):
    if set(reviews) != set(late.JOBS):
        return False
    for name, seed in late.JOBS.items():
        r = reviews[name]
        if (r["name"] != name or r["seed"] != seed or r["study"] != late.STUDY
                or r["state"] != "compared" or r["promote"] is not False):
            return False
        for role in ("parent", "off"):
            row = r["summary"][role]
            if (row["pairs"] != 32 or row["new_faults"] != 0
                    or any(row["lost"][k] for k in ("passed", "balance", "stand", "command"))):
                return False
        candidate = r["summary"]["parent"]
        if candidate["recovered"]["passed"] <= 0 or candidate["changed"] <= 0:
            return False
    return True


def gate(base):
    reviews = {}
    for name in late.JOBS:
        path = base / "v2-review1186" / (name + ".json")
        if not fresh.wait_for(base / "v2-deadline968", path, LIMIT, late.JOBS):
            return "hold"
        recomputed = late.review(base, name)
        expected = panels.fit.pin(path)
        audit = (base / "v2-review1188/follow.log").read_text()
        require(sum(line.split()[1:3] == [name, expected] for line in audit.splitlines()) == 1
                and recomputed == late.pairs.read(path, expected), "changed physical review")
        reviews[name] = recomputed
        print(now().isoformat(), name, expected, flush=True)
    return "pass" if eligible(reviews) else "stop"


def plan(stage, suffix):
    seed, priority = JOBS[suffix]
    base, stem = stage.parent, "control1189" + suffix
    data = late.pairs.read(stage / "inputs.json", INPUTS)
    entry = data["seeds"][str(seed)]
    previous = late.pairs.read(base / "v2-frozen1182/inputs.json", fresh.INPUTS)["seeds"][str(seed)]
    groups = {f"{stem}b{i}": panel for i, panel in enumerate(panels.PANEL_SETS[STUDY])}
    spec = dict(study=STUDY, board=1, seed=seed, roles="reference", groups=groups)
    require(entry["spec"] == spec and entry["code"] == panels.FRESH_CODES[STUDY]
            and all(entry[k] == previous[k] for k in ("plans", "inputs")), "changed M2 draw")
    with TemporaryDirectory(dir=base, prefix="v2-pre1189") as tmp:
        kit = Path(tmp)
        panels.fit.store(kit / "request.json", spec)
        panels.fit.marks(kit / "files.sha256", [kit / "request.json"])
        panels.prepare(kit, panels.request(kit))
        cfg, role, _ = panels.admission(kit)
        require(cfg["role"] == entry["role"] and role["inputs"] == entry["inputs"]
                and role["pins"]["panels"] == entry["plans"]
                and len(role["pins"]["rows"]) == 16, "different physical enrollment")
    launcher = prior.launcher(base, base / "v2-deadline968", groups)
    for old, new in (("v2-frozen1175", stage.name), (prior.STAGE, STAGE)):
        require(launcher.count(old) == 1, "unrecognized binding")
        launcher = launcher.replace(old, new)
    subprocess.run(["bash", "-n"], input=launcher, text=True, check=True)
    dependency = "v2-control118620" if suffix == "10" else "v2-control118910"
    return base / ("v2-" + stem), spec, launcher, priority, dependency


def now():
    return datetime.now(fresh.KST)


def follow(stage, plans, output):
    base = stage.parent
    queue = base / "v2-deadline968"
    status = gate(base)
    if status != "pass":
        return status + ": 1186 paired evidence"
    for suffix in JOBS:
        limit = LIMIT if suffix == "10" else LIMIT + timedelta(seconds=945)
        args = plans[suffix]
        name = args[0].name
        no_prior_draw(base)
        panels.fit.checked(stage, "stage.sha256", STAGE)
        if stopped(queue, 1) or now() >= limit:
            return "hold: time or scheduler"
        prior.register(queue, *args)
        print(now().isoformat(), "registered", name, flush=True)
        if not fresh.wait_for(queue, queue / name / "result.json", limit + timedelta(minutes=66), [name]):
            return "hold: incomplete candidate screen"
        panels.fit.checked(base / name, "review.ok")
        panels.fit.checked(base / name, "acquisition.ok")
        _, _, results = report.collect(base, late_pin=INPUTS)
        result = results[JOBS[suffix][0]]
        require(not result["missing"] and len(result["rows"]) == 16, "missing screen receipts")
        with (output / (name + ".md")).open("x", encoding="utf-8") as stream:
            stream.write(report.report(base, late_pin=INPUTS))
        if result["first"] != "pass":
            return result["first"] + ": candidate-only " + name
    return "hold: passed candidate-only screen, matched controls required"


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("check", "follow"))
    args = cli.parse_args()
    source = Path.cwd()
    stage = source.parent / "v2-frozen1189"
    require(source.name == "v2-plan1189" and all(Path(m.__file__).resolve().is_relative_to(source)
            for m in (panels, fresh, prior, late, report)), "wrong admission source")
    os.environ["GO2_BOARD"] = "1"
    panels.fit.checked(stage, "stage.sha256", STAGE)
    panels.fit.checked(source, stage / "stage.sha256", STAGE)
    no_prior_draw(stage.parent)
    report.inputs(stage.parent, late_pin=INPUTS)
    plans = {suffix: plan(stage, suffix) for suffix in JOBS}
    print(now().isoformat(), "1189 preflight passed", flush=True)
    if args.action == "follow":
        verdict = follow(stage, plans, stage.parent / "v2-review1189")
        print(now().isoformat(), verdict, flush=True)


if __name__ == "__main__":
    main()
