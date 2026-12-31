"""Gate the first public fresh M2 screen on the verified continuous brake.

Run the controller from v2-frozen1182. The independently pinned admission
script and report live in v2-plan1182. No simulator runs in this process.
"""
from argparse import ArgumentParser
from datetime import datetime, timedelta, timezone
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import time

from workbench.research.analysis import go2_gen2_deadline_all_stops_pairs as pairs
from workbench.research.support import go2_gen2_deadline_panels as panels
from workbench.research.support import go2_gen2_deadline_register_transfer as prior

STAGE = "f4a1492e5f3727c5f99660d1c0daefa947f31f5d584b96d01130b6f548f17c94"
DRAW = "226bc7fb3a1f858c7c3036d53a9ebb3e3c89f5d8e6f9c5bd3b33250da4d5b35d"
INPUTS = "779b82143d606bb21a483aed617ec5de55920bfa5201823fcbef5a16197eb2cd"
KST = timezone(timedelta(hours=9))
# Reserve 14h26 for validation (including this screen), 4h53m20s for the
# untouched study and 2h for archival. No new training allowance.
LATEST = datetime(2026, 12, 31, 14, tzinfo=KST) - timedelta(hours=21, minutes=19, seconds=21)
JOBS = {"10": (226101, 139), "20": (226102, 140)}
STUDY = "screen1182"


def eligible(reviews):
    if set(reviews) != set(pairs.JOBS):
        return False
    for name, seed in pairs.JOBS.items():
        review = reviews[name]
        if (review["name"] != name or review["seed"] != seed
                or review["study"] != pairs.STUDY or review["state"] != "compared"
                or review["promote"] is not False):
            return False
        for baseline in ("summary", "summary_1175"):
            for role in ("parent", "off"):
                row = review[baseline][role]
                if (row["pairs"] != 32 or row["new_faults"] != 0
                        or any(row["lost"][k] != 0 for k in ("passed", "balance", "stand", "command"))):
                    return False
        if review["summary"]["parent"]["recovered"]["passed"] <= 0:
            return False
    return True


def gate(base):
    reviews = {}
    for name in pairs.JOBS:
        audit = pairs.review(base, name)
        panels.fit.require(audit == pairs.transfer.read(base / "v2-review1181" / (name + ".json")),
                           "changed 1181 comparison")
        scores = panels.fit.read(base / name / "scores.json")
        panels.fit.require(all(row["evidence"]["code"] == panels.FRESH_CODE
                               for rows in scores["records"].values() for row in rows.values()),
                           "different effective 1181 controller")
        reviews[name] = audit
    return eligible(reviews)


def plan(stage, suffix):
    seed, priority = JOBS[suffix]
    base, stem = stage.parent, "control1182" + suffix
    data = pairs.transfer.read(stage / "inputs.json", INPUTS)
    groups = {f"{stem}b{i}": panel for i, panel in enumerate(panels.PANEL_SETS[STUDY])}
    spec = dict(board=1, seed=seed, study=STUDY, roles="reference", groups=groups)
    registered = data["seeds"][str(seed)]
    panels.fit.require(data["study"] == STUDY and data["input_only"] is True
                       and data["sealed"] is False and data["promote"] is False
                       and data["draw"] == panels.FRESH_M2 and registered["spec"] == spec
                       and registered["code"] == panels.FRESH_CODE, "different 1182 preflight")
    with TemporaryDirectory(dir=base, prefix="v2-pre1182") as tmp:
        kit = Path(tmp)
        panels.fit.store(kit / "request.json", spec)
        panels.fit.marks(kit / "files.sha256", [kit / "request.json"])
        panels.prepare(kit, panels.request(kit))
        cfg, role, _ = panels.admission(kit)
        panels.fit.require(cfg["role"] == registered["role"] and role["inputs"] == registered["inputs"]
                           and role["pins"]["panels"] == registered["plans"]
                           and len(role["pins"]["rows"]) == 16, "changed physical enrollment")
    launcher = prior.launcher(base, base / "v2-deadline968", groups)
    for old, new in (("v2-frozen1175", stage.name), (prior.STAGE, STAGE)):
        panels.fit.require(launcher.count(old) == 1, "unrecognized launcher")
        launcher = launcher.replace(old, new)
    subprocess.run(["bash", "-n"], input=launcher, text=True, check=True)
    dependency = "v2-control118120" if suffix == "10" else "v2-control118210"
    return base / ("v2-" + stem), spec, launcher, priority, dependency


def wait_for(queue, path, limit, jobs):
    from .go2_gen2_deadline_supervisor import stopped
    while True:
        if stopped(queue, 1) or datetime.now(KST) >= limit:
            return False
        for name in jobs:
            result = queue / name / "result.json"
            if result.exists() and panels.fit.read(result)["state"] != "verified":
                raise ValueError("failed physical acquisition " + name)
        if path.is_file() and path.stat().st_size > 0:
            return True
        time.sleep(6)


def follow(stage, registrations, output):
    from ..analysis import go2_gen2_deadline_fresh_report as report

    base = stage.parent
    queue = base / "v2-deadline968"
    for name in pairs.JOBS:
        if not wait_for(queue, base / "v2-review1181" / (name + ".json"), LATEST, pairs.JOBS):
            return "hold: time or scheduler"
    if not gate(base):
        return "stop: 1181 regression or no recovery"
    for suffix, args in registrations.items():
        from .go2_gen2_deadline_supervisor import stopped
        name = args[0].name
        # One completed public draw consumes its published per-role budget.
        limit = LATEST if suffix == "10" else LATEST + timedelta(seconds=945)
        if stopped(queue, 1) or datetime.now(KST) >= limit:
            return "hold: time or scheduler"
        panels.fit.checked(stage, "stage.sha256", STAGE)
        panels.fit.checked(base / "v2-draw1182", "draw.sha256", DRAW)
        prior.register(queue, *args)
        print(datetime.now(KST).isoformat(), "registered", name, flush=True)
        if not wait_for(queue, queue / name / "result.json", limit + timedelta(minutes=66), [name]):
            return "hold: missing result or stopped"
        # Require the full physical receipt, including both authenticated captures.
        panels.fit.checked(base / name, "review.ok")
        panels.fit.checked(base / name, "acquisition.ok")
        _, _, results = report.collect(base)
        first = results[JOBS[suffix][0]]["first"]
        path = output / (name + ".md")
        with path.open("x", encoding="utf-8") as stream:
            stream.write(report.report(base))
        print(datetime.now(KST).isoformat(), name, first, flush=True)
        if first != "pass":
            return first + ": candidate-only " + name
    return "hold: both candidate screens passed, matched controls required"


def main():
    from ..analysis import go2_gen2_deadline_fresh_report as report

    parser = ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("check", "follow"))
    mode = parser.parse_args().action
    source = Path.cwd()
    stage = source.parent / "v2-frozen1182"
    panels.fit.require(source.name == "v2-plan1182" and
                       all(Path(module.__file__).resolve().is_relative_to(source)
                           for module in (panels, prior, pairs, report)), "wrong admission source")
    panels.fit.checked(stage, "stage.sha256", STAGE)
    panels.fit.checked(source, stage / "stage.sha256", STAGE)
    panels.fit.checked(source.parent / "v2-draw1182", "draw.sha256", DRAW)
    os.environ["GO2_BOARD"] = "1"
    report.inputs(stage.parent)
    requests = {suffix: plan(stage, suffix) for suffix in JOBS}
    print(datetime.now(KST).isoformat(), "input checks passed", flush=True)
    if mode == "follow":
        output = source.parent / "v2-review1182"
        output.mkdir(exist_ok=True)
        verdict = follow(stage, requests, output)
        print(datetime.now(KST).isoformat(), verdict, flush=True)


if __name__ == "__main__":
    main()
