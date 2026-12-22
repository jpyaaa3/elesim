"""Time the real Pilot CUDA worker with a fixed reachable target and no DDS."""
from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing
from pathlib import Path
import time


def worker(channel, model, world, digest, seed):
    from elesim_pilot import curobo_warmup
    from elesim_pilot.arm_trajectory import _curobo_worker_process

    if seed is not None:
        curobo_warmup.SEED = seed
    _curobo_worker_process(channel, str(model), str(world), digest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--world", type=Path, required=True)
    parser.add_argument("--seed", type=Path)
    args = parser.parse_args()
    files = [args.model / name for name in ("metadata.json", "arm.urdf", "robot.yml")]
    digest = tuple(hashlib.sha256(p.read_bytes()).hexdigest() for p in [*files, args.world])
    request = dict(
        digest=digest, expected_bounds=json.loads(files[0].read_text())["q_bounds"],
        base=[[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]],
        start=[-.12, 0., 0., 0.],
        # zed-mini CPU forward kinematics at [-.07, .1, .05, .03].
        target=[.5284359101080415, .001010530606129904, -.027271832809734883],
    )
    ctx = multiprocessing.get_context("spawn")
    parent, child = ctx.Pipe()
    process = ctx.Process(target=worker, args=(child, args.model, args.world, digest, args.seed))
    started = time.monotonic()
    process.start()
    child.close()
    try:
        for index in range(3):
            parent.send(request)
            while parent.poll(240):
                reply = parent.recv()
                if reply["type"] == "stage":
                    continue
                if not reply.get("ok"):
                    raise RuntimeError(reply)
                end = time.monotonic()
                print(json.dumps(dict(query=index + 1, seconds=end - started,
                                      samples=len(reply["positions"]))), flush=True)
                started = end
                break
            else:
                raise TimeoutError("cuRobo worker stalled")
        parent.send({"type": "stop"})
    finally:
        parent.close()
        process.join(10)
        if process.is_alive():
            process.kill()
            process.join()
    if process.exitcode:
        raise RuntimeError(f"worker exited with {process.exitcode}")


if __name__ == "__main__":
    main()
