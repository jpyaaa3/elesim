"""Host-side scheduler for the Dec 31 Sim study. All times include KST.

One daemon per lane can be restarted independently. A launch has a single
immutable intent, a lock inherited by its monitor and process, and a receipt.
Physical jobs are never resubmitted on the strength of a missed heartbeat.
"""
import argparse
import contextlib
import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import time
import traceback

GPU = {1: "GPU-bad354e5-f275-d990-caab-8aa0025827d1",
       2: "GPU-a40782b2-881c-e285-2a8e-66cae9162a01"}
KST = datetime.timezone(datetime.timedelta(hours=9))
GIB = 1 << 30
SELF = Path(__file__).resolve()
LABEL = re.compile(r"[a-z][a-z0-9-]{2,62}")


def epoch(clock):
    return int(datetime.datetime.fromisoformat(clock + "+09:00").timestamp())


LIMIT = {1: epoch("2026-12-31T14:00:00"), 2: epoch("2026-12-30T08:55:00")}


def when():
    return datetime.datetime.now(KST).isoformat(timespec="seconds")


def admission(gpu, seconds, now, free, forecast):
    if now + seconds + 120 >= LIMIT[gpu]:
        return "expired"
    if free <= (4 + forecast)*GIB:
        return "space"
    return "ready"


def save(path, value, *, once=False):
    temp = path.with_suffix(f".{os.getpid()}.tmp")
    with temp.open("w") as out:
        json.dump(value, out, sort_keys=True, allow_nan=False)
        out.flush()
        os.fsync(out.fileno())
    if once:
        try:
            os.link(temp, path)
        finally:
            temp.unlink()
    else:
        temp.replace(path)


def read(path):
    return json.loads(path.read_bytes())


def pin(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@contextlib.contextmanager
def lock(path):
    with path.open("a") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            yield None
        else:
            yield stream.fileno()


def identity(pid):
    try:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[19]
    except FileNotFoundError:
        return None


def check(kit, marker, expected=None):
    path = kit / marker
    if not path.is_file() or path.is_symlink() or (expected and pin(path) != expected):
        raise ValueError(f"unknown or changed manifest {path}")
    subprocess.run(["sha256sum", "--quiet", "-c", marker], cwd=kit, check=True, timeout=100)
    return pin(path)


def verify_gpu(gpu):
    cmd = ["nvidia-smi", "-i", str(gpu), "--query-gpu=uuid", "--format=csv,noheader"]
    if subprocess.check_output(cmd, text=True, timeout=10).strip() != GPU[gpu]:
        raise ValueError("GPU identity changed")


def resources(root, job, *, stop=False):
    """Only consider this job's exact mount, label, container ID and GPU."""
    top = root.parent.with_name("go2-gen2-v2-field413")
    found = []
    for trial in job["trials"]:
        run = top / ("jobs-" + trial) / "optimized"
        path = run / "control/resources.json"
        if not path.exists():
            continue
        manifest = read(path)
        token = manifest["bench_id"]
        for item in manifest["resources"]:
            if not item["name"].startswith("elesim-bench-" + token[:16] + "-"):
                raise ValueError("resource mismatch")
            cmd = ["docker", "container", "inspect", item["id"] or item["name"]]
            proc = subprocess.run(cmd, text=True, capture_output=True, timeout=8)
            if proc.returncode:
                if "no such" in proc.stderr.lower():
                    continue
                raise ValueError(proc.stderr)
            obj, = json.loads(proc.stdout)
            labels = obj["Config"]["Labels"]
            requests = obj["HostConfig"]["DeviceRequests"]
            mounted = {v["Source"] for v in obj["Mounts"]}
            if not (obj["Image"] == item["image"] and labels["io.elesim.bench_id"] == token
                    and obj["Name"] == "/" + item["name"] and labels["io.elesim.role"] == "sim"
                    and (not item["id"] or obj["Id"] == item["id"])
                    and len(requests) == 1 and requests[0]["DeviceIDs"] == [GPU[job["gpu"]]]
                    and str(run / "work/trials") in mounted):
                raise ValueError("unowned bench resource")
            if obj["State"]["Running"]:
                found.append(obj["Id"])
                if stop:
                    subprocess.run(["docker", "stop", "--time", "5", obj["Id"]],
                                   check=True, timeout=15)
    return found


def stopped(root, gpu):
    return any((root/key).exists() for key in ("STOP", "DONE", f"STOP{gpu}"))


def register(root, args):
    names = [args.kit, *args.require, *args.trials]
    if not all(LABEL.fullmatch(s) for s in names) or not args.kit.startswith("v2-"):
        raise ValueError("unsafe job identifier")
    if not (60 <= args.seconds <= 8*3600 and 1 <= args.gib <= 64):
        raise ValueError("bad reservation")
    kit = root.parent / args.kit
    if kit.is_symlink() or (kit/"run.rc").exists() or (kit/"run.log").exists():
        raise ValueError("non-fresh job")
    digest = check(kit, "files.sha256", args.pin)
    if not any(s.split()[-1] == "run.sh" for s in (kit/"files.sha256").read_text().splitlines()):
        raise ValueError("unbound job")
    job = dict(kit=args.kit, gpu=args.gpu, uuid=GPU[args.gpu], seconds=args.seconds,
               gib=args.gib, require=args.require, trials=args.trials, pin=digest,
               registered=when(), priority=args.priority)
    path = root / args.kit
    path.mkdir(exist_ok=False)
    save(path/"job.json", job, once=True)
    print(json.dumps(job))


def eligible(root, job):
    # A failed ancestor is terminal even if another dependency is still running.
    # Never treat an unstarted ancestor as successful or reuse a different run.
    pending = False
    stack = [(name, frozenset()) for name in job["require"]]
    while stack:
        previous, ancestors = stack.pop()
        if not isinstance(previous, str) or not LABEL.fullmatch(previous) or previous in ancestors:
            return "corrupt"
        parent = root / previous
        receipt = parent / "result.json"
        try:
            if not receipt.exists():
                pending = True
                if (parent/"job.json").exists():
                    deps = read(parent/"job.json")["require"]
                    if not isinstance(deps, list):
                        return "corrupt"
                    stack.extend((name, ancestors | {previous}) for name in deps)
                continue
            data = read(receipt)
            if data["state"] != "verified":
                return "blocked"
            if pin(root.parent / previous / "review.ok") != data["review"]:
                return "corrupt"
        except (OSError, ValueError, KeyError, TypeError):
            return "corrupt"
    return "waiting" if pending else "ready"


def finish(folder, job, code):
    kit = folder.parent.parent / job["kit"]
    result = dict(finished=when(), state="failed", code=code, request=pin(folder/"job.json"))
    try:
        if code == 0 and (kit/"run.rc").read_text().strip() == "0":
            check(kit, "files.sha256", job["pin"])
            result.update(review=check(kit, "review.ok"), state="verified")
    except Exception as exc:
        result["error"] = str(exc)
    save(folder/"result.json", result, once=True)
    return result


def abort(root, job, process):
    # Each run.sh is placed in a fresh session, unrelated users share the host.
    if process.poll() is None:
        os.killpg(process.pid, signal.SIGTERM)
    try:
        resources(root, job, stop=True)
    finally:
        try:
            process.wait(timeout=12)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait(timeout=5)


def worker(root, folder, fd):
    job = read(folder/"job.json")
    kit = root.parent/job["kit"]
    gpu = job["gpu"]
    # A preflight error before intent used to leave the highest priority job
    # eligible forever. Retry only the input check, never the physical run.
    for attempt in range(2):
        try:
            check(kit, "files.sha256", job["pin"])
            break
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            if not attempt:
                time.sleep(1)
                continue
            save(folder/"result.json", dict(finished=when(), state="failed", code=126,
                 request=pin(folder/"job.json"), phase="input", error=str(exc)), once=True)
            return
    verify_gpu(gpu)
    start = time.time()
    if (stopped(root, gpu) or eligible(root, job) != "ready" or
            admission(gpu, job["seconds"], start, shutil.disk_usage(root).free, job["gib"]) != "ready"):
        return
    save(folder/"intent.json", dict(started=when(), pid=os.getpid(), token=identity(os.getpid()),
                                    request=pin(folder/"job.json")), once=True)
    env = dict(os.environ, GO2_BOARD=str(gpu), GO2_UUID=GPU[gpu], GO2_UNTIL=str(LIMIT[gpu]))
    end = min(start + job["seconds"], LIMIT[gpu])
    with (kit/"run.log").open("xb") as out:
        proc = subprocess.Popen(["bash", "run.sh"], cwd=kit, env=env, stdout=out,
                                stderr=subprocess.STDOUT, pass_fds=(fd,), start_new_session=True)
        save(folder/"pid.json", dict(pid=proc.pid, token=identity(proc.pid), until=end))
        while proc.poll() is None:
            free = shutil.disk_usage(root).free
            if time.time() >= end or free < (4+job["gib"])*GIB or stopped(root, gpu):
                abort(root, job, proc)
                finish(folder, job, 124)
                return
            save(folder/"running.json", dict(time=when(), free=free))
            try:
                proc.wait(timeout=max(0.25, min(35, end-time.time())))
            except subprocess.TimeoutExpired:
                pass
        finish(folder, job, proc.returncode)


def orphan_clear(root, job):
    """Prove absence by mount when an orphan's resource manifest is unreadable."""
    top = root.parent.with_name("go2-gen2-v2-field413")
    trials = job["trials"]
    if not trials or not all(isinstance(t, str) and LABEL.fullmatch(t) for t in trials):
        return False
    paths = {str(top / ("jobs-" + t) / "optimized/work/trials") for t in trials}
    # Include created and restarting containers. Never stop by mount alone.
    def query(*args):
        return subprocess.run(["docker", *args], text=True, capture_output=True,
                              timeout=8, check=True).stdout
    ids = query("container", "ls", "-aq", "--no-trunc").split()
    for start in range(0, len(ids), 32):
        batch = ids[start:start+32]
        rows = query("container", "inspect", "--format", "{{json .Mounts}}", *batch).splitlines()
        if len(rows) != len(batch):
            return False
        for row in rows:
            mounts = json.loads(row)
            if not isinstance(mounts, list) or any(m["Source"] in paths for m in mounts):
                return False
    return True


def dispatch(root, gpu):
    pending, active, statuses = [], [], {}
    for path in sorted(root.glob("v2-*/job.json")):
        folder = path.parent
        try:
            job = read(path)
            if (job["kit"] != folder.name or job["gpu"] not in GPU
                    or not isinstance(job["trials"], list)):
                raise ValueError("invalid registration")
        except (OSError, ValueError, KeyError, TypeError):
            statuses[folder.name] = "corrupt"
            continue
        if job["gpu"] != gpu:
            continue
        result = folder/"result.json"
        if result.exists():
            try:
                statuses[folder.name] = read(result)["state"]
            except (OSError, ValueError, KeyError, TypeError):
                statuses[folder.name] = "corrupt"
            continue
        if (folder/"intent.json").exists():
            kit = root.parent/folder.name
            # The worker and its child inherit the lane lock. A broken
            # PID receipt must not prevent inspecting that lock and Docker.
            damaged = False
            alive = False
            if (folder/"pid.json").exists():
                try:
                    data = read(folder/"pid.json")
                    if (type(data["pid"]) is not int or data["pid"] <= 0
                            or not isinstance(data["token"], str) or not data["token"].isdigit()):
                        raise ValueError("invalid process receipt")
                    alive = identity(data["pid"]) == data["token"]
                except (OSError, TypeError, ValueError, KeyError):
                    damaged = True
            with lock(root/f"running{gpu}.lock") as fd:
                try:
                    containers = resources(root, job, stop=time.time() >= LIMIT[gpu] or stopped(root, gpu))
                except (OSError, ValueError, TypeError, KeyError, AttributeError, subprocess.SubprocessError) as exc:
                    try:
                        clear = fd is not None and not alive and orphan_clear(root, job)
                    except (OSError, ValueError, TypeError, KeyError, subprocess.SubprocessError):
                        clear = False
                    if not clear:
                        active.append(dict(name=folder.name, alive=alive, containers=[],
                                           resource_error=str(exc), damaged_pid=damaged))
                        continue
                    save(result, dict(finished=when(), state="failed", code=125, phase="resources",
                                      request=pin(path), error=str(exc)), once=True)
                    statuses[folder.name] = "failed"
                    continue
                if fd is None or alive or containers:
                    active.append(dict(name=folder.name, alive=bool(alive), containers=containers,
                                       damaged_pid=damaged))
                else:
                    code = ""
                    if not damaged:
                        try:
                            code = (kit/"run.rc").read_text().strip()
                        except (OSError, UnicodeError):
                            pass
                    statuses[folder.name] = finish(folder, job, 0 if code == "0" else 125)["state"]
            continue
        # A partial registration must never poison priority sorting or win
        # the lane repeatedly. Leave active resource ownership checks strict.
        if (job.get("uuid") != GPU[gpu] or not LABEL.fullmatch(folder.name)
                or not isinstance(job.get("require"), list)
                or not all(isinstance(t, str) and LABEL.fullmatch(t)
                           for t in job["trials"] + job["require"])
                or not isinstance(job.get("registered"), str)
                or not isinstance(job.get("pin"), str)
                or not re.fullmatch("[0-9a-f]{64}", job["pin"])
                or any(type(job.get(k)) is not int for k in ("priority", "gib", "seconds"))
                or not 1 <= job["gib"] <= 64 or not 60 <= job["seconds"] <= 8*3600):
            statuses[folder.name] = "corrupt"
            continue
        status = eligible(root, job)
        if status == "ready":
            status = admission(gpu, job["seconds"], time.time(), shutil.disk_usage(root).free,
                               job["gib"] + 4)
        statuses[folder.name] = status
        if status == "ready":
            pending.append((job["priority"], job["registered"], folder))
    done = stopped(root, gpu) or time.time() >= LIMIT[gpu]
    state = dict(time=when(), pid=os.getpid(), token=identity(os.getpid()), uuid=GPU[gpu],
                 active=active, jobs=statuses, free=shutil.disk_usage(root).free,
                 stop=done, until=LIMIT[gpu])
    if not active and pending and not done:
        with lock(root/f"running{gpu}.lock") as fd:
            if fd is not None:
                folder = min(pending)[2]
                proc = subprocess.Popen([sys.executable, "-B", str(SELF), str(root), "work",
                                         str(folder), str(fd)], pass_fds=(fd,), start_new_session=True)
                state.update(dispatch=folder.name, worker=proc.pid)
    save(root/f"lane{gpu}.json", state)
    return not (done and not active)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    subs = parser.add_subparsers(dest="action", required=True)
    sub = subs.add_parser("register")
    sub.add_argument("kit")
    sub.add_argument("pin")
    sub.add_argument("--seconds", type=int, required=True)
    sub.add_argument("--gib", type=int, default=4)
    sub.add_argument("--priority", type=int, default=10)
    sub.add_argument("--require", nargs="*", default=[])
    sub.add_argument("--trials", nargs="*", default=[])
    sub.add_argument("--gpu", type=int, choices=GPU, required=True)
    sub = subs.add_parser("work")
    sub.add_argument("folder", type=Path)
    sub.add_argument("fd", type=int)
    sub = subs.add_parser("serve")
    sub.add_argument("gpu", type=int, choices=GPU)
    args = parser.parse_args()
    root = args.root.resolve(strict=True)
    if args.action == "register":
        register(root, args)
    elif args.action == "work":
        worker(root, args.folder, args.fd)
    else:
        board = args.gpu
        with lock(root/f"owner{board}.lock") as fd:
            if fd is None:
                return
            verify_gpu(board)
            print(when(), "watch", board, os.getpid(), flush=True)
            while True:
                try:
                    if not dispatch(root, board):
                        save(root/f"closed{board}.json", dict(time=when(), board=board))
                        return
                except Exception:
                    traceback.print_exc()
                time.sleep(12)


if __name__ == "__main__":
    main()
