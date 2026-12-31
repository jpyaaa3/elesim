"""Run one authorized stage-two batch on the installation used for screening.

The caller holds one study lock per GPU during the paired development and
retention streams. Physical runs are immutable. A scoring error is handled
separately and never causes automatic resubmission of a physical batch.
"""
import argparse
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import threading
import time

from workbench.tools.bench.catalog import ROOT, Plan, Stage
from workbench.tools.bench.compose import ComposeExecutor
from workbench.tools.bench.evidence import inventory, write_json
from workbench.tools.bench.runner import run, verify
from ..analysis.go2_robust_acceptance_registry import checked_path, digest, fingerprint, read, require
from .go2_gen2_chain import watch_space
from .go2_gen2_stage_two import checkpoints, expand
from .go2_gen2_stage_two_development import registered, batches

GPUS = {"GPU-bad354e5-f275-d990-caab-8aa0025827d1": 1,
        "GPU-a40782b2-881c-e285-2a8e-66cae9162a01": 2}
REPLAY = tuple(f"keep2-{n:02d}" for n in range(10))
PATHS = dict(sim_source="payload/runtime/docker/sim/app",
             protocol_source="payload/runtime/common/protocol",
             model="payload/data/models/assemblies/zed-mini",
             arm_camera="payload/data/calibration/cameras/zed_mini.hand_eye.json",
             sim_yaml="payload/config/sim/config.yaml", research="workbench/research/experiments",
             engine="../engine-input")
IMAGE = "sha256:1cc64bc8bea928d5e8738a943cf2329f0aabdd3f0439027f32e7e464e76a8a7e"


def authorization(work, approval_file, approval_pin, review_file, review_pin):
    approval = read(checked_path(approval_file.parent, approval_file.name, approval_pin))
    review = read(checked_path(review_file.parent, review_file.name, review_pin))
    require(approval["eligible"] is True and approval["promote"] is False
            and approval["stage"] == approval["criteria_version"] == 2
            and approval["gpu_uuid"] in GPUS and review["gpu_uuid"] == approval["gpu_uuid"]
            and review["bundle"] == approval["screen_bundle"] and review["stop"] is False
            and review["next_trial"] == work.name and review["approval_sha256"] == approval_pin
            and review["promote"] is False and review["weights"] == approval["weights"]
            and review["retention_sha256"] == approval["retention_sha256"], "unauthorized trial")
    root = work.parent
    parents = checkpoints(root)
    require({k:fingerprint(Path(p)) for k,p in parents.items()} == approval["weights"],
            "unapproved actors")
    if work.name in REPLAY:
        recipe = read(checked_path(approval_file.parent, "retention.json", approval["retention_sha256"]))
        k = REPLAY.index(work.name)
        require(review["split"] == "retention" and set(review["inputs"]) == set(REPLAY[:k])
                and recipe["replay_required"] is True and len(recipe["cases"]) == 78,
                "wrong replay prefix")
        cases = recipe["cases"][8*k:8*k+8]
        require(read(work/"plans/public.json") == cases, "different retained scenes")
        rows = expand(cases, parents)
    else:
        require(work.name in {b.name for b in batches(0)}, "not an ordered development batch")
        parents, rows = registered(work, registration_sha256=approval["registration_sha256"],
                                   weights=parents, approval_sha256=approval_pin,
                                   authorization=(review_file, review_pin))
    for name, pin in review["inputs"].items():
        checked_path(root, f"jobs-{name}/transport.json", pin)
    return approval, parents, rows


def physical_inputs(work, parents, approval):
    values = dict({key:str((work/path).resolve()) for key,path in PATHS.items()}, **parents)
    physical = {key:inventory(Path(path)) for key,path in values.items()}
    require(digest([physical, approval["gpu_uuid"], IMAGE]) == approval["screen_bundle"],
            "different physical configuration before launch")
    return values


def batch_plan(work, parents, rows, approval):
    inputs = physical_inputs(work, parents, approval)
    target = work/"plans/d2.json"
    if not target.exists():
        with target.open("x") as out:
            json.dump(rows, out, sort_keys=True, allow_nan=False)
    require(read(target) == rows and not target.is_symlink(), "unexpected expanded plan")
    inputs["cases"] = str(target)
    stage = Stage("arm" if all(c.get("gen2_probe") for c in rows) else "d2",
                  "workbench.research.experiments.go2_gen2_run",
                  ("--model","{model}","--source","{research}","--config","{sim_yaml}",
                   "--plan","{cases}","--output","{run}/trials","--engine","{engine}"),
                  role="sim", gpu=True, timeout_s=2400, inputs=tuple(inputs), writes=("trials",),
                  runtime_sources=("sim_source","protocol_source"))
    return Plan("optimized", "walking", {"probe":stage.name+" acquisition only", "optimized":True},
                inputs, {}, [stage], "trials/receipt.json")


class ScreenedSim(ComposeExecutor):
    """Bind the Sim image already owned and used by this installation."""
    def __init__(self, prefix, reference):
        self.reference = reference
        super().__init__(prefix, reference["instance"], gpu=reference["gpu_uuid"])

    def preflight(self, plan, run):
        proof = super().preflight(plan, run)
        ref = self.reference
        for key in ("kind","install_uuid","project","context","engine_id","gpu_uuid","instance"):
            require(proof[key] == ref[key], "changed installation "+key)
        require(set(self.services) == set(ref["roles"]) == {"sim"}, "not a Sim-only run")
        previous = ref["roles"]["sim"]
        actual = json.loads(self._docker("image","inspect",IMAGE))[0]
        require(actual["Id"] == previous["image_id"] == IMAGE
                and actual["Config"]["Labels"] == previous["image_labels"]
                and actual["Config"]["Labels"]["io.elesim.install_uuid"] == self.owner["install_uuid"]
                and previous["service"] == self.services["sim"]["service"], "changed Sim owner or image")
        proof["configured_sim_image"] = self.services["sim"]["image_id"]
        proof["cohort_reference_sha256"] = ref["cohort_reference_sha256"]
        self.services["sim"] = previous
        proof["roles"] = self.services
        return proof


def acquire(work, reference, plan, approval, lock_fd, extra):
    root = work.parent
    uuid = approval["gpu_uuid"]
    index = GPUS[uuid]
    require(os.path.samefile(lock_fd, root/f"go2-gen2-gpu{index}.lock"), "wrong GPU lock")
    fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    actual = subprocess.check_output(["nvidia-smi","-i",str(index),"--query-gpu=uuid",
                                      "--format=csv,noheader"], text=True).strip()
    require(actual == uuid == reference["gpu_uuid"], "wrong physical GPU")
    job = root / ("jobs-"+work.name)
    free = shutil.disk_usage(root).free
    require(free > 5*2**30, "insufficient disk reserve")
    executor = ScreenedSim(root.parent.parent, reference)
    job.mkdir(exist_ok=False)
    state = dict(job=plan.name, pid=os.getpid(), gpu=uuid, started=time.time(), free=free, **extra)
    write_json(job/"state.json", state)
    path = job/plan.name
    done = threading.Event()
    monitor = threading.Thread(target=watch_space, args=(job,done), daemon=True)
    monitor.start()
    try:
        run(plan, path, executor)
    finally:
        done.set()
        monitor.join()
    meta = verify(path)
    require(meta["complete"] and meta["accepted"] and meta["executor"]["gpu_uuid"] == uuid
            and meta["executor"]["roles"]["sim"]["image_id"] == IMAGE, "incomplete acquisition")
    require(read(path/"work/trials/engine.json") ==
            read(root/("jobs-"+approval["screen"])/"optimized/work/trials/engine.json"),
            "native engine changed")
    verified = dict(job=plan.name, manifest=fingerprint(path/"manifest.json"),
                    result=fingerprint(path/"work"/plan.result))
    write_json(job/"state.json", dict(state, verified=verified, finished=time.time(),
                                        free_after=shutil.disk_usage(root).free))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("approval", type=Path)
    parser.add_argument("approval_pin")
    parser.add_argument("review", type=Path)
    parser.add_argument("review_pin")
    parser.add_argument("lock_fd", type=int)
    args = parser.parse_args()
    require(ROOT == Path.cwd(), "worker must run in its registered source tree")
    approval, parents, rows = authorization(ROOT, args.approval, args.approval_pin,
                                            args.review, args.review_pin)
    plan = batch_plan(ROOT, parents, rows, approval)
    report = read(checked_path(ROOT.parent, approval["screen"]+"-decision.json",
                               approval["screen_sha256"]))
    require(report["eligible_for_A"] is True and report["weights"] == approval["weights"],
            "different shortlisted candidate")
    reference = read(ROOT.parent/("jobs-"+approval["screen"])/"optimized/manifest.json")["executor"]
    acquire(ROOT, reference, plan, approval, args.lock_fd,
            dict(approval_sha256=args.approval_pin, review_sha256=args.review_pin))


if __name__ == "__main__":
    main()
