"""Time the real Pilot CUDA worker with a fixed reachable target and no DDS."""
from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing
from pathlib import Path
import time


def worker(channel, model, world, digest, seed, startup):
    from elesim_pilot import curobo_warmup
    from elesim_pilot.arm_trajectory import _curobo_worker_process

    if seed is not None:
        curobo_warmup.SEED = seed
    _curobo_worker_process(channel, str(model), str(world), digest, startup_channel=startup)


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
    events, sender = ctx.Pipe(duplex=False)
    process = ctx.Process(target=worker, args=(child, args.model, args.world, digest, args.seed, sender))
    started = time.monotonic()
    process.start()
    child.close()
    sender.close()
    try:
        previous = started
        warmups = []
        while events.poll(240):
            stage, timestamp, cache, reason = events.recv()
            print(json.dumps(dict(startup=stage, cache=cache, since_spawn_s=timestamp-started,
                                  previous_stage_s=timestamp-previous)), flush=True)
            previous = timestamp
            if stage == "failed":
                raise RuntimeError(reason)
            if stage in ("joint_warmup", "position_ik_warmup"):
                warmups.append(stage)
            if stage == "ready":
                if warmups != ["joint_warmup", "position_ik_warmup"]:
                    raise AssertionError(f"unexpected warmup sequence before ready: {warmups}")
                break
        else:
            raise TimeoutError("cuRobo startup stalled")
        for index in range(3):
            query_started = time.monotonic()
            solved_ik = False
            parent.send(request)
            while parent.poll(240):
                reply = parent.recv()
                if reply["type"] == "stage":
                    print(json.dumps(dict(query=index+1, stage=reply["stage"],
                                          elapsed_s=time.monotonic()-query_started)), flush=True)
                    if reply["stage"] == "Initializing CUDA position IK solver":
                        raise AssertionError(f"query {index+1} initialized position IK after ready")
                    if reply["stage"] == "Solving position IK":
                        solved_ik = True
                    continue
                if not reply.get("ok"):
                    raise RuntimeError(reply)
                if not solved_ik:
                    raise AssertionError(f"query {index+1} did not exercise position IK")
                end = time.monotonic()
                print(json.dumps(dict(query=index + 1, seconds=end - query_started, since_spawn_s=end-started,
                                      samples=len(reply["positions"]))), flush=True)
                break
            else:
                raise TimeoutError("cuRobo worker stalled")
        parent.send({"type": "stop"})
    finally:
        events.close()
        parent.close()
        process.join(10)
        if process.is_alive():
            process.kill()
            process.join()
    if process.exitcode:
        raise RuntimeError(f"worker exited with {process.exitcode}")


if __name__ == "__main__":
    main()
