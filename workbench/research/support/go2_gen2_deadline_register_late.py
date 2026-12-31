"""On a measured rejection, enqueue the original v10 with a late-load brake.

This CPU process never starts a simulator. The GPU1 supervisor owns both
halves of the paired public diagnostic. A failed audit cannot admit a job.
"""
from argparse import ArgumentParser
from datetime import datetime, timedelta
import os
from pathlib import Path
import subprocess
import time
import traceback

from ..analysis import go2_gen2_deadline_fresh_report as report
from ..analysis import go2_gen2_deadline_late_pairs as late
from ..analysis.go2_gen2_deadline_plant_parity import inspect
from . import go2_gen2_deadline_panels as panels
from . import go2_gen2_deadline_register_fresh as fresh
from . import go2_gen2_deadline_register_transfer as prior
from .go2_gen2_deadline_supervisor import stopped


STAGE = "2576451b6d745d8e54025a68e78ae0f178e1bb85af0fc52aeab19349096822b4"
INPUTS = "c7298b916ac379efd49cec996e952914e56437a61c6bbe0b9e20a613ae8a426d"
JOBS = {"10": (226101, "103610", "103611", 141), "20": (226102, "113410", "113411", 142)}
REGRESSION = "stop: 1181 regression or no recovery"
REJECT = "reject: candidate-only v2-control1182"
require = panels.fit.require


def plan(stage, suffix):
    base = stage.parent
    seed, m2, impact, priority = JOBS[suffix]
    data = fresh.pairs.transfer.read(stage / "inputs.json", INPUTS)
    require(data["study"] == late.STUDY and data["input_only"] and not data["promote"]
            and not data["physical_parity"] and inspect(base, seed, m2, impact, late.STUDY)
            == data["seeds"][str(seed)], "changed 1186 inputs")
    stem = "control1186" + suffix
    groups = {f"{stem}b{i}": panel for i, panel in enumerate(panels.PANEL_SETS[late.STUDY])}
    spec = dict(board=1, seed=seed, study=late.STUDY, roles="controls", groups=groups)
    shell = prior.launcher(base, base / "v2-deadline968", groups)
    for old, new in (("v2-frozen1175", stage.name), (prior.STAGE, STAGE)):
        require(shell.count(old) == 1, "unrecognized launcher binding")
        shell = shell.replace(old, new)
    subprocess.run(["bash", "-n"], input=shell, text=True, check=True)
    return base / ("v2-" + stem), spec, shell, priority, "v2-control" + m2


def decision(base, message):
    """Use the log as a wake-up only. Reconstruct the evidence independently."""
    if message == REGRESSION:
        require(not fresh.gate(base), "1181 verdict mismatch")
        return True
    if message not in {REJECT + key for key in fresh.JOBS}:
        return False
    require(fresh.gate(base), "1182 should not have been dispatched")
    _, _, results = report.collect(base)
    for suffix, (seed, _) in fresh.JOBS.items():
        kit = base / ("v2-control1182" + suffix)
        panels.fit.checked(kit, "review.ok")
        panels.fit.checked(kit, "acquisition.ok")
        row = results[seed]
        require(not row["missing"] and len(row["rows"]) == 16, "partial 1182 evidence")
        if message == REJECT + suffix:
            require(row["first"] == "reject", "unconfirmed 1182 rejection")
            return True
        require(row["first"] == "pass", "ineligible second screen")
    return False


def now():
    return datetime.now(fresh.KST)


def rejection(base):
    log = base / "v2-review1182" / "follow.log"
    while now() < fresh.LATEST and not stopped(base / "v2-deadline968", 1):
        raw = log.read_text()
        if raw.endswith("\n"):
            _, _, message = raw.splitlines()[-1].partition(" ")
            if message.startswith(("stop:", "reject:", "hold:")):
                return decision(base, message)
            if "Traceback (most recent call last):" in raw:
                return False
        time.sleep(6)
    return False


def audit(base, name, output, limit):
    queue = base / "v2-deadline968"
    if not fresh.wait_for(queue, queue / name / "result.json", limit, [name]):
        raise TimeoutError(name)
    panels.fit.checked(base / name, "review.ok")
    panels.fit.checked(base / name, "acquisition.ok")
    data = late.review(base, name)
    path = output / (name + ".json")
    receipt = panels.fit.store(path, data)
    print(now().isoformat(), name, receipt, data["summary"], flush=True)


def follow(stage, plans, output, *, delivery=False):
    base = stage.parent
    queue = base / "v2-deadline968"
    if delivery:
        from .go2_gen2_deadline_register_delivery import confirmed_loss
        if not confirmed_loss(base):
            return "hold: missing independent evidence"
    elif not rejection(base):
        return "hold: no verified rejection before admission deadline"
    panels.fit.checked(stage, "stage.sha256", STAGE)
    if stopped(queue, 1) or now() >= fresh.LATEST:
        return "hold: scheduler or time limit"
    # Both seeds belong to one predeclared public comparison. Record
    # failures individually, never retry or start another candidate here.
    registered, failed = [], []
    for args in plans.values():
        name = args[0].name
        try:
            require(not stopped(queue, 1) and now() < fresh.LATEST, "admission closed")
            prior.register(queue, *args)
            registered.append(name)
            print(now().isoformat(), "registered", name, flush=True)
        except Exception:
            traceback.print_exc()
            failed.append(name)
    limit = fresh.LATEST + timedelta(minutes=150)
    for name in registered:
        try:
            audit(base, name, output, limit)
        except Exception:
            traceback.print_exc()
            failed.append(name)
    require(not failed, ("incomplete paired study", failed))
    return "compared: public controls only, no promotion"


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("check", "follow"))
    mode = parser.parse_args().action
    source = Path.cwd()
    stage = source.parent / "v2-frozen1186"
    require(source.name == "v2-plan1186" and all(Path(module.__file__).resolve().is_relative_to(source)
            for module in (panels, prior, fresh, report, late)), "wrong admission source")
    panels.fit.checked(stage, "stage.sha256", STAGE)
    panels.fit.checked(source, stage / "stage.sha256", STAGE)
    os.environ["GO2_BOARD"] = "1"
    plans = {suffix: plan(stage, suffix) for suffix in JOBS}
    print(now().isoformat(), "input checks passed", flush=True)
    if mode == "follow":
        result = follow(stage, plans, stage.parent / "v2-review1186")
        print(now().isoformat(), result, flush=True)


if __name__ == "__main__":
    main()
