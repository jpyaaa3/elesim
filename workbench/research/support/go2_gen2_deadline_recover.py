"""Keep the pinned supervisor available without resubmitting physical jobs."""
import argparse
import datetime
from pathlib import Path
import subprocess
import time

from workbench.research.support import go2_gen2_deadline_supervisor as q


def recover(root, driver, digest, gpu, now):
    if now >= q.LIMIT[gpu]-120 or q.stopped(root, gpu) or (root/f"closed{gpu}.json").exists():
        return "closed"
    try:
        state = q.read(root/f"lane{gpu}.json")
        age = now - datetime.datetime.fromisoformat(state["time"]).timestamp()
        if (0 <= age < 40 and state["uuid"] == q.GPU[gpu]
                and state["until"] == q.LIMIT[gpu] and not state["stop"]):
            return "current"
    except (OSError, ValueError, TypeError, KeyError):
        pass
    with q.lock(root/f"owner{gpu}.lock") as fd:
        if fd is None:
            return "locked"
    q.check(driver, "stage.sha256", digest)
    q.verify_gpu(gpu)
    if q.stopped(root, gpu) or time.time() >= q.LIMIT[gpu]-120:
        return "closed"
    # serve reclaims the owner lock and inspects inherited running locks.
    # No command to stop a worker or reissue a physical trial lives here.
    with (driver/f"recovery{gpu}.log").open("ab") as out:
        subprocess.Popen(["/usr/bin/python3", "-B", str(q.SELF), str(root), "serve", str(gpu)],
                         cwd=driver, stdout=out, stderr=subprocess.STDOUT, start_new_session=True)
    return "launched"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("digest")
    args = parser.parse_args()
    driver = Path.cwd()
    root = driver.parent/"v2-deadline968"
    q.check(driver, "stage.sha256", args.digest)
    with q.lock(driver/"recovery.lock") as fd:
        if fd is None:
            return
        retry = {}
        while time.time() < max(q.LIMIT.values()):
            states = {}
            for gpu in q.GPU:
                try:
                    now = time.time()
                    if now < retry.get(gpu, 0):
                        states[gpu] = "backoff"
                        continue
                    states[gpu] = recover(root, driver, args.digest, gpu, now)
                    if states[gpu] == "launched":
                        retry[gpu] = now + 90
                        print(q.when(), gpu, "restored supervisor", flush=True)
                except Exception as exc:
                    states[gpu] = dict(error=repr(exc))
            q.save(driver/"recovery.json", dict(time=q.when(), states=states, pin=args.digest))
            time.sleep(10)


if __name__ == "__main__":
    main()
