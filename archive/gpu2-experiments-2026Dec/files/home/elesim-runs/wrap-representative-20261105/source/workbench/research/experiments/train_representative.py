"""Run one fresh representative policy, validation selection, then final test.

Invoke from a source checkout on the Linux training host. CUDA is restricted to
the explicitly requested physical GPU before any child imports torch/Genesis.
Other users' processes and the main checkout are never stopped or modified.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[3]
OVERLAY = "payload/runtime/docker/sim/app/elesim_sim/rl/configs/representative.yaml"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--stamp", required=True)
    parser.add_argument("--iterations", type=int, default=1500)
    parser.add_argument("--n-envs", type=int, default=256)
    parser.add_argument("--eval-envs", type=int, default=8)
    args = parser.parse_args(argv)
    if min(args.iterations, args.n_envs, args.eval_envs) < 1:
        parser.error("iterations and environment counts must be positive")
    facts = subprocess.check_output([
        "nvidia-smi", "-i", str(args.gpu),
        "--query-gpu=index,uuid,name,memory.used,utilization.gpu", "--format=csv,noheader"
    ], text=True).strip()
    gpu_uuid = facts.split(",")[1].strip()
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu_uuid, PYTHONUNBUFFERED="1")
    # The selected source snapshot, rather than another checkout registered
    # by an editable install in the shared conda environment.
    env["PYTHONPATH"] = os.pathsep.join(str(ROOT / path) for path in (
        "payload/runtime/docker/sim/app", "payload/runtime/common/protocol"))
    output = ROOT / "workbench/evidence/generated/wrap_representative" / args.stamp
    output.mkdir(parents=True, exist_ok=False)
    status = dict(phase="prepared", gpu=facts, cuda_visible_devices=gpu_uuid,
                  pid=os.getpid(), started_unix=time.time(), arguments=vars(args))

    def publish():
        temporary = output / "status.pending.json"
        temporary.write_text(json.dumps(status, indent=2))
        temporary.replace(output / "status.json")

    def run(phase, module, tokens):
        command = [sys.executable, "-u", "-m", module, *tokens]
        status.update(phase=phase, command=command)
        print(f"[experiment] {phase}: {command}", flush=True)
        with (output / f"{phase}.log").open("x") as handle:
            child = subprocess.Popen(command, cwd=ROOT, env=env, stdout=handle,
                                     stderr=subprocess.STDOUT)
            status["child_pid"] = child.pid
            publish()
            code = child.wait()
        if code:
            status.update(phase=f"{phase}_failed", exit_code=code)
            publish()
            raise SystemExit(code)

    publish()
    run("train", "elesim_sim.rl.train", ["--overlay", OVERLAY,
        "--iterations", str(args.iterations), "--stamp", args.stamp,
        "--set", f"runtime.n_envs={args.n_envs}"])
    run_dir = ROOT / "var/rl/sim/wrap_representative" / f"stage3_{args.stamp}"
    checkpoints = sorted((p for p in run_dir.glob("model_*.pt") if p.stem[6:].isdigit()),
                         key=lambda p: int(p.stem[6:]))
    if not checkpoints:
        status.update(phase="failed_no_checkpoint")
        publish()
        raise SystemExit("training produced no checkpoint")
    indices = sorted({max(0,len(checkpoints)//3-1), max(0,2*len(checkpoints)//3-1),
                      len(checkpoints)-1})
    validation_args = ["--overlay", OVERLAY, "--partition", "validation",
        "--set", f"runtime.n_envs={args.eval_envs}", "--episodes", str(args.eval_envs),
        "--out", str(output / "validation.json")]
    for index in indices:
        validation_args.extend(("--checkpoint", str(checkpoints[index])))
    run("validation", "elesim_sim.rl.goal_eval", validation_args)
    selected = json.loads((output / "validation.json").read_text())["selected_checkpoint"]
    run("test", "elesim_sim.rl.goal_eval", ["--overlay", OVERLAY,
        "--checkpoint", selected, "--partition", "test",
        "--set", f"runtime.n_envs={args.eval_envs}", "--episodes", str(args.eval_envs),
        "--out", str(output / "test.json")])
    status.update(phase="complete", selected_checkpoint=selected, finished_unix=time.time())
    publish()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
