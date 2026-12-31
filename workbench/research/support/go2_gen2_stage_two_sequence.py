"""Run the two ordered evidence streams under a single GPU lock.

Launch in an immutable scorer snapshot with root/registration.json and the
selected actor registry. No trial directory is reused as a new acquisition.
Keep the prior decisions, expanded plans, original captures and scoring logs.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from threading import Event

from ..analysis.go2_gen2_public_record import frozen
from ..analysis.go2_gen2_stage_two_admission import audit
from ..analysis.go2_gen2_stage_two_candidate import rank, evaluate
from ..analysis.go2_gen2_stage_two_replay import TRIALS, decision
from ..analysis.go2_robust_acceptance_registry import checked_path, fingerprint, read, require
from .go2_gen2_stage_two_development import batches
from .go2_gen2_stage_two_dispatch import GPUS


def select(results, retention_sha256):
    require(len(results) == 2 and {r["gpu_uuid"] for r in results} == set(GPUS),
            "waiting for both public studies")
    require(len({r["registration_sha256"] for r in results}) == 1,
            "different development registrations")
    for r in results:
        require(r["promote"] is False and r["eligible"] is ("rejected" not in r),
                "inconclusive evidence")
    eligible = [r for r in results if r["eligible"]]
    if not eligible:
        return None
    return dict(min(eligible, key=rank), retention_sha256=retention_sha256)


def worker(root, name, snapshot, source, retention):
    """Share sealed inputs without touching any existing job or writable tree."""
    work = root/name
    require(not (root/("jobs-"+name)).exists(), "already captured "+name)
    if name in TRIALS:
        start = TRIALS.index(name)*8
        (work/"plans").mkdir(parents=True)
        frozen(work/"plans/public.json", retention["cases"][start:start+8])
    else:
        require(name in {b.name for b in batches(0)} and (work/"plans/public.json").is_file(),
                "unregistered trial")
    for folder in ("workbench","payload"):
        shutil.copytree(source/folder, work/folder, copy_function=os.link, symlinks=True,
                        ignore=shutil.ignore_patterns("__pycache__"))
    # The worker ships only the acquisition experiment to Sim. All scoring
    # and authorization code lives outside that dependency closure.
    files = ("support/go2_gen2_stage_two_dispatch.py",
             "support/go2_gen2_stage_two_development.py",
             "analysis/go2_robust_acceptance_registry.py", "analysis/__init__.py")
    for file in files:
        rel = Path("workbench/research")/file
        (work/rel).parent.mkdir(exist_ok=True)
        # Public screens using this dispatcher already carry the dependency.
        target = work/rel
        if target.exists():
            require(not target.is_symlink() and target.is_file()
                    and fingerprint(target) == fingerprint(snapshot/rel),
                    "different worker dependency " + file)
        else:
            os.link(snapshot/rel, target, follow_symlinks=False)
    return work


def command(module, args):
    return [sys.executable, "-Bu", "-m", "workbench.research."+module, *map(str, args)]


def initial(root, location, split, approval_pin, retention_pin):
    auth = location/"approval.json", approval_pin
    if split == "retention":
        return decision(root, *auth, location/"retention.json", retention_pin, [])
    require(split == "development", "unexpected stream")
    return audit(root, *auth, [])


def sequence(root, location, split, lock, stop):
    try:
        return _sequence(root, location, split, lock, stop)
    except BaseException:
        stop.set()
        raise


def _sequence(root, location, split, lock, stop):
    approval_path = location/"approval.json"
    pin = fingerprint(approval_path)
    approval = read(approval_path)
    recipe_pin = approval["retention_sha256"]
    recipe = read(checked_path(location,"retention.json",recipe_pin))
    report = initial(root, location, split, pin, recipe_pin)
    done = []
    while True:
        prior = location/f"{split}-{len(done):02d}.json"
        frozen(prior, report)
        prior_pin = fingerprint(prior)
        trial = report["next_trial"]
        print(datetime.now().isoformat(), split, len(done), prior_pin, trial, flush=True)
        if report["stop"]:
            stop.set()
            return 3
        if trial is None:
            require(report["retained" if split=="retention" else "paired_motion"] is True,
                    "incomplete without a next trial")
            return 0
        if stop.is_set():
            return 3
        require(set(done) == set(report["inputs"]) and report["bundle"] == approval["screen_bundle"],
                "unexpected authorization")
        work = worker(root, trial, Path.cwd(), root/approval["screen"], recipe)
        if stop.is_set():
            return 3
        fd = lock.fileno()
        with (location/(trial+".log")).open("x") as log:
            env = dict(os.environ, PYTHONPATH=".")
            args = [approval_path,pin,prior,prior_pin,fd]
            process = subprocess.Popen(command("support.go2_gen2_stage_two_dispatch",args),
                                       env=env, cwd=work, stdout=log, stderr=subprocess.STDOUT, pass_fds=(fd,))
            print(datetime.now().isoformat(),trial,process.pid,flush=True)
            require(process.wait() == 0, "acquisition incomplete "+trial)
        done.append(trial)
        params = [root,trial,approval_path,pin]
        if split == "retention":
            args = [*params,location/"retention.json",recipe_pin]
            module = "analysis.go2_gen2_stage_two_replay"
        else:
            args = [*params,prior,prior_pin]
            module = "analysis.go2_gen2_stage_two_transport"
        with (location/(trial+"-review.log")).open("x") as log:
            result = subprocess.run(command(module,args), stdout=log, stderr=subprocess.STDOUT)
        if split == "retention":
            require(result.returncode in (0,3), "retention review failed "+trial)
            report = read(location/(trial+"-review.log"))
            require(result.returncode == (3 if report["stop"] else 0), "contradictory retention")
        else:
            require(result.returncode == 0, "transport review failed "+trial)
            report = audit(root, approval_path, pin, done)
        require(fingerprint(prior) == prior_pin and fingerprint(approval_path) == pin,
                "review or approval changed during acquisition")


def execute(root, location, approval_pin):
    approval = read(checked_path(location, "approval.json", approval_pin))
    gpu = approval["gpu_uuid"]
    snapshot = root/approval["screen"]
    require(snapshot.name.endswith("arm") and approval["eligible"] is True
            and approval["promote"] is False, "invalid choice")
    checked = evaluate(root,snapshot.name[:-3],gpu,approval["registration_sha256"])
    require(approval == dict(checked, retention_sha256=approval["retention_sha256"]),
            "changed public observations")
    require(not any((root/("jobs-"+t)).exists()
                    for t in (*TRIALS, *(b.name for b in batches(0)))), "previous exposure")
    stop = Event()
    with (root/f"go2-gen2-gpu{GPUS[gpu]}.lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        with ThreadPoolExecutor(max_workers=2) as workers:
            futures = [workers.submit(sequence,root,location,s,lock,stop)
                       for s in ("development","retention")]
            codes = [f.result() for f in futures]
    frozen(location/"result.json",dict(approval=approval_pin,streams=codes,promote=False,
                                      paired_and_retained=codes == [0,0]))
    return max(codes)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("location", type=Path)
    cli.add_argument("approval_pin")
    args = cli.parse_args()
    return execute(args.root.resolve(), args.location.resolve(), args.approval_pin)


if __name__ == "__main__":
    raise SystemExit(main())
