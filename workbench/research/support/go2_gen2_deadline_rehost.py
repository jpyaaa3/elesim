"""Bind 1206 and its public follow-up trials to the installed demo Sim."""
import fcntl
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import threading
import time

# The child driver imports this file directly. Its workbench is the trial clone.
from workbench.research.support import go2_gen2_stage_two_dispatch as dispatch
from workbench.research.analysis.go2_robust_acceptance_registry import (
    digest, fingerprint, read, require,
)
from workbench.tools.bench.catalog import ROOT, Plan, Stage
from workbench.tools.bench.compose import ComposeExecutor
from workbench.tools.bench.evidence import inventory, write_json
from workbench.tools.bench.runner import run, verify


IMAGE = "sha256:158b50f53ca8199ec83421f78dd807add41f97a531c3125c72f65bffdaf94d7d"
PRIOR = "sha256:1cc64bc8bea928d5e8738a943cf2329f0aabdd3f0439027f32e7e464e76a8a7e"
PYTHONPATH = "/opt/openrobots/lib/python3.10/site-packages"
BUILD = "03a2e6f95fecc3ec43651249a8072242bdc460509b32a7912859c50d9474fdea"
ENGINE = "5ab8fcd196b83ff89b84fdc62349d4d656442f8ea986aa57858658e2c1b0d03e"
COHORT = "8bcffbc647034dc4dc4fd5f84e9e3aa05fdef1ceb976185c1e6415e8b5a71945"
GPU = "GPU-bad354e5-f275-d990-caab-8aa0025827d1"
SERVICE = "svc-demo-sim-readiness-ff682c948f18f02a09da2a4a8415bfcc6b97bf92b2e638a28b2261fb36206ea6"
OWNER = dict(kind="installed-compose", install_uuid="3fc3487e-0788-4a76-a152-e485144b0d0b",
             context="default", engine_id="2ee9c1c8-0d97-43a9-82eb-dfef7cda0ae3",
             project="elesim-merry", instance="demo", gpu_uuid=GPU)
OLD_LABELS = {
    "com.docker.compose.project": OWNER["project"],
    "com.docker.compose.service": "sim",
    "com.docker.compose.version": "5.0.1",
    "io.elesim.build_fingerprint": "d5b1a232433de4e527109b1f5a0848b59d2260480f0866f96ae34c04ca669f2a",
    "io.elesim.install_uuid": OWNER["install_uuid"],
    "org.opencontainers.image.version": "22.04",
}
LABELS = OLD_LABELS | {"io.elesim.build_fingerprint": BUILD}
TRIAL = re.compile(r"control(?:1206[12][012]|1211[12]0|(?:121[68]|1225|123[13])[12][12]|(?:1227|1232)[12]1)b[01]")


def reference_check(ref):
    require(all(ref.get(k) == v for k, v in OWNER.items())
            and ref["cohort_reference_sha256"] == COHORT and ref["configured_sim_image"] == IMAGE
            and set(ref["roles"]) == {"sim"}, "wrong demo installation or reference")
    old = ref["roles"]["sim"]
    require(old["service"] == SERVICE and old["image_id"] == dispatch.IMAGE == PRIOR
            and old["pythonpath"] == PYTHONPATH
            and old["image_labels"] == OLD_LABELS, "changed prior Sim evidence")


def batch_plan(work, parents, rows, approval):
    require(TRIAL.fullmatch(work.name) and approval["trial"] == work.name
            and approval["screen"] == "supportempty03" and approval["image"] == IMAGE
            and approval["gpu_uuid"] == GPU and approval["parents"] == parents
            and parents and not parents.keys() & dispatch.PATHS.keys()
            and rows and all(row["split"] == "screen" for row in rows), "unauthorized rehost trial")
    inputs = {k: str((work/v).resolve()) for k, v in dispatch.PATHS.items()} | parents
    physical = {key: inventory(Path(value)) for key, value in inputs.items()}
    require(digest([physical, GPU, IMAGE]) == approval["screen_bundle"],
            "different physical configuration before launch")
    target = work/"plans/d2.json"
    require(not target.is_symlink() and fingerprint(target) == approval["cases"]
            and read(target) == rows, "different registered public plan")
    inputs["cases"] = str(target)
    stage = Stage("d2", "workbench.research.experiments.go2_gen2_run",
                  ("--model", "{model}", "--source", "{research}", "--config", "{sim_yaml}",
                   "--plan", "{cases}", "--output", "{run}/trials", "--engine", "{engine}"),
                  role="sim", gpu=True, timeout_s=2400, inputs=tuple(inputs), writes=("trials",),
                  runtime_sources=("sim_source", "protocol_source"))
    return Plan("optimized", "walking", {"probe": "d2 acquisition only", "optimized": True},
                inputs, {}, [stage], "trials/receipt.json")


class ScreenedSim(ComposeExecutor):
    def __init__(self, prefix, reference):
        reference_check(reference)
        self.reference = reference
        super().__init__(prefix, OWNER["instance"], gpu=GPU)

    def preflight(self, plan, run):
        reference_check(self.reference)
        cases = Path(plan.inputs["cases"])
        require(TRIAL.fullmatch(cases.parent.parent.name) and cases == ROOT/"plans/d2.json",
                "wrong public trial path")
        proof = super().preflight(plan, run)
        require(all(proof.get(k) == v for k, v in OWNER.items())
                and set(self.services) == {"sim"} and proof["roles"] == self.services,
                "changed demo installation")
        sim = self.services["sim"]
        actual, = json.loads(self._docker("image", "inspect", IMAGE))
        require(sim["service"] == SERVICE and sim["image_id"] == actual["Id"] == IMAGE
                and sim["pythonpath"] == PYTHONPATH
                and sim["image_labels"] == actual["Config"]["Labels"] == LABELS
                and LABELS["io.elesim.install_uuid"] == self.owner["install_uuid"],
                "changed demo Sim image or service")
        proof.update(reference_sim_image=self.reference["roles"]["sim"]["image_id"],
                     cohort_reference_sha256=COHORT, configured_sim_image=sim["image_id"],
                     rehost=dict(trial=ROOT.name, image=IMAGE, build=BUILD, engine=ENGINE))
        return proof


def check_engine(root, path):
    prior = root/"jobs-supportempty03/optimized/work/trials/engine.json"
    folder = path/"work/trials"
    current = folder/"engine.json"
    audit = folder/"engine-audit.json"
    require(fingerprint(prior) == ENGINE and not current.is_symlink()
            and fingerprint(current) == ENGINE, "different engine bytes")
    require(audit.is_file() and not audit.is_symlink() and read(audit).get("engine_sha256") == ENGINE,
            "missing engine audit")
    return fingerprint(audit)


def acquire(work, reference, plan, approval, lock_fd, extra):
    require(work == ROOT and TRIAL.fullmatch(work.name) and lock_fd == 8
            and extra == dict(experiment=work.name, training=False, promote=False),
            "unauthorized rehost acquisition")
    root = work.parent
    require(os.path.samefile(lock_fd, root/"go2-gen2-gpu1.lock"), "wrong GPU lock")
    fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    actual = subprocess.check_output(["nvidia-smi", "-i", "1", "--query-gpu=uuid",
                                      "--format=csv,noheader"], text=True).strip()
    require(actual == GPU == reference["gpu_uuid"], "wrong physical GPU")
    expected = batch_plan(work, approval["parents"], read(work/"plans/d2.json"), approval)
    require(plan == expected, "changed public acquisition plan")
    job = root/("jobs-"+work.name)
    free = shutil.disk_usage(root).free
    require(free > 5*2**30, "insufficient disk reserve")
    executor = ScreenedSim(root.parent.parent, reference)
    job.mkdir(exist_ok=False)
    state = dict(job=plan.name, pid=os.getpid(), gpu=GPU, started=time.time(), free=free, **extra)
    write_json(job/"state.json", state)
    path = job/plan.name
    done = threading.Event()
    monitor = threading.Thread(target=dispatch.watch_space, args=(job, done), daemon=True)
    monitor.start()
    try:
        run(plan, path, executor)
    finally:
        done.set()
        monitor.join()
    meta = verify(path)
    proof = meta["executor"]
    require(meta["complete"] and meta["accepted"] and proof["gpu_uuid"] == GPU
            and proof["roles"]["sim"]["image_id"] == proof["configured_sim_image"] == IMAGE
            and proof["reference_sim_image"] == dispatch.IMAGE
            and proof["rehost"] == dict(trial=work.name, image=IMAGE, build=BUILD, engine=ENGINE),
            "incomplete rehost acquisition")
    verified = dict(job=plan.name, manifest=fingerprint(path/"manifest.json"),
                    result=fingerprint(path/"work"/plan.result), engine_audit=check_engine(root, path))
    write_json(job/"state.json", dict(state, verified=verified, finished=time.time(),
                                        free_after=shutil.disk_usage(root).free))
