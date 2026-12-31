"""One-time audit of this study's GPU2 bench after the scheduler deadline.

No host process is signalled. Without --release this only reads evidence.
The writer runs after the ordinary closeout and before the GPU2 handoff.
"""
import argparse
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import time


PREFIX = Path("/home/hckang/ws/newsim")
ROOT = PREFIX/"diagnostics/go2-gen2-v2/v2-deadline968"
TOP = PREFIX/"diagnostics/go2-gen2-v2-field413"
INSTALL = "3fc3487e-0788-4a76-a152-e485144b0d0b"
ENGINE = "2ee9c1c8-0d97-43a9-82eb-dfef7cda0ae3"
CONTEXT = "default"
PROJECT = "elesim-merry"
GPU = "GPU-a40782b2-881c-e285-2a8e-66cae9162a01"
IMAGE = "sha256:1cc64bc8bea928d5e8738a943cf2329f0aabdd3f0439027f32e7e464e76a8a7e"
KST = timezone(timedelta(hours=9))
LIMIT = datetime(2026, 12, 30, 8, 55, tzinfo=KST).timestamp()
END = LIMIT + 300
LABEL = re.compile(r"[a-z][a-z0-9-]{2,62}")
HEX = re.compile("[a-f0-9]{64}")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def window():
    require(LIMIT <= time.time() < END, "outside GPU2 handoff window")


def _bytes(path):
    require(path.resolve(strict=True) == path and path.is_file()
            and path.stat().st_uid == os.getuid(), "unowned or indirect file")
    return path.read_bytes()


def _exec(*cmd, timeout=6):
    env = dict(os.environ, PATH="/usr/bin:/bin")
    for key in ("DOCKER_HOST", "DOCKER_CONTEXT", "DOCKER_CONFIG"):
        env.pop(key, None)
    p = subprocess.run(cmd, capture_output=True, text=True, check=True, timeout=timeout, env=env)
    return p.stdout.strip()


def docker(*cmd, timeout=6):
    return _exec("/usr/bin/docker", "--context", CONTEXT, *cmd, timeout=timeout)


def identity():
    manifest = json.loads(_bytes(PREFIX/"install-ownership.json"))
    pin = manifest["docker"]
    require(manifest["prefix_realpath"] == str(PREFIX) and manifest["install_uuid"] == INSTALL
            and pin["project"] == PROJECT and pin["context"] == CONTEXT
            and pin["engine_id"] == ENGINE, "installation pin mismatch")
    require(docker("info", "--format", "{{.ID}}") == ENGINE, "Docker Engine changed")
    require(_exec("/usr/bin/nvidia-smi", "-i", "2", "--query-gpu=uuid",
                  "--format=csv,noheader") == GPU, "GPU2 changed")


def intent(folder):
    """Match the immutable launch request, including completed jobs with orphaned Sim."""
    raw = _bytes(folder/"job.json")
    job = json.loads(raw)
    if job["gpu"] != 2:
        return None
    evidence = json.loads(_bytes(folder/"intent.json"))
    require(job["uuid"] == GPU and job["kit"] == folder.name and LABEL.fullmatch(folder.name)
            and evidence["request"] == hashlib.sha256(raw).hexdigest()
            and isinstance(job["trials"], list) and all(LABEL.fullmatch(t) for t in job["trials"])
            and type(evidence["pid"]) is int and evidence["pid"] > 1
            and re.fullmatch(r"[0-9]+", evidence["token"]), "invalid GPU2 intent")
    return job, evidence


def process(folder, evidence, *, supervisor=False):
    """Read-only host liveness. A recycled PID has no authority of any kind."""
    pid = evidence["pid"]
    require(type(pid) is int and pid > 1, "bad PID")
    proc = Path("/proc")/str(pid)
    try:
        fields = (proc/"stat").read_text().rsplit(")", 1)[1].split()
        if fields[0] in ("Z", "X") or fields[19] != evidence["token"]:
            return False
        require(int(fields[2]) == int(fields[3]) == pid and proc.stat().st_uid == os.getuid(),
                "session or process owner changed")
        argv = (proc/"cmdline").read_bytes().rstrip(b"\0").decode().split("\0")
        cwd = (proc/"cwd").readlink()
        if supervisor:
            script = ROOT/"workbench/research/support/go2_gen2_deadline_supervisor.py"
            expected = ["/usr/bin/python3", "-B", str(script), str(ROOT), "work", str(folder)]
            require(argv[:-1] == expected and argv[-1].isdigit() and cwd == ROOT,
                    "unexpected supervisor")
        else:
            require(argv == ["bash", "run.sh"] and cwd == ROOT.parent/folder.name,
                    "unexpected run script")
        return True
    except (FileNotFoundError, ProcessLookupError):
        return False


def held(paths):
    """Observe kernel ownership without opening or taking a scheduler lock."""
    watched = {}
    for path in paths:
        if path.exists():
            st = path.stat()
            watched[(os.major(st.st_dev), os.minor(st.st_dev), st.st_ino)] = path.name
    found = set()
    for line in Path("/proc/locks").read_text().splitlines():
        fields = line.split()
        if len(fields) < 6 or fields[1] != "FLOCK":
            continue
        major, minor, inode = fields[5].split(":")
        key = int(major, 16), int(minor, 16), int(inode)
        if key in watched:
            found.add(watched[key])
    return sorted(found)


@dataclass(frozen=True)
class Target:
    folder: Path
    trial: str
    token: str
    name: str
    cid: str

    @property
    def run(self):
        return TOP/f"jobs-{self.trial}"/"optimized"


def targets(folder, trial):
    path = TOP/f"jobs-{trial}"/"optimized/control/resources.json"
    if not path.exists():
        return []
    manifest = json.loads(_bytes(path))
    token = manifest["bench_id"]
    require(re.fullmatch("[a-f0-9]{32}", token), "invalid bench token")
    result = []
    for item in manifest["resources"]:
        name = item["name"]
        require(name in (f"elesim-bench-{token[:16]}-d2", f"elesim-bench-{token[:16]}-arm")
                and item["image"] == IMAGE and item["gpu_uuid"] == GPU,
                "unrecognized resource")
        # An empty ID is possible immediately before compose run. Monitor
        # the name for staleness but never authorize a stop from the name.
        require(item["id"] is None or HEX.fullmatch(item["id"]), "invalid container ID")
        result.append(Target(folder, trial, token, name, item["id"]))
    return result


def live():
    """Do not suppress CLI errors, including a missing socket or context."""
    lines = docker("container", "ls", "--all", "--no-trunc", "--format", "{{.Names}} {{.ID}}",
                   "--filter", "status=created", "--filter", "status=running",
                   "--filter", "status=restarting", "--filter", "status=paused",
                   "--filter", "label=io.elesim.bench_id",
                   "--filter", f"label=io.elesim.install_uuid={INSTALL}",
                   "--filter", "label=io.elesim.role=sim")
    return dict(line.split() for line in lines.splitlines())


def confirm(target):
    """Check a live immutable ID, its process and its mount against a fresh intent."""
    job, _ = intent(target.folder)
    require(target.trial in job["trials"] and target in targets(target.folder, target.trial)
            and target.cid and HEX.fullmatch(target.cid), "unbound container")
    obj, = json.loads(docker("container", "inspect", target.cid))
    labels = obj["Config"]["Labels"]
    req = obj["HostConfig"]["DeviceRequests"]
    state = obj["State"]
    require(obj["Id"] == target.cid and obj["Name"] == "/"+target.name and obj["Image"] == IMAGE
            and labels["io.elesim.bench_id"] == target.token
            and labels["io.elesim.install_uuid"] == INSTALL
            and labels["io.elesim.role"] == "sim" and labels["com.docker.compose.project"] == PROJECT
            and len(req) == 1 and req[0]["DeviceIDs"] == [GPU]
            and obj["HostConfig"]["NetworkMode"] == "none"
            and str(obj["Config"]["User"]).split(":")[0] == str(os.getuid())
            and state["Running"] and not state.get("Paused") and not state.get("Restarting")
            and state["Pid"] > 1 and state["StartedAt"],
            "unowned, stale or inactive bench")
    matches = [m for m in obj["Mounts"] if m["Destination"] == "/bench/run/trials"]
    require(len(matches) == 1 and matches[0]["Source"] == str(target.run/"work/trials")
            and matches[0]["Type"] == "bind" and matches[0]["RW"] is True, "wrong run mount")
    return state["Pid"], state["StartedAt"]


def stop(target):
    """Never use a container name, GPU-wide action or host signal."""
    window()
    process_identity = confirm(target)
    identity()
    require(confirm(target) == process_identity, "changed instance")
    window()
    require(time.time()+15 < END, "too late for bounded stop")
    docker("container", "stop", "--time", "5", target.cid, timeout=12)


def audit(*, release=False):
    if release:
        window()
    identity()
    report = dict(time=datetime.now(KST).isoformat(timespec="seconds"), hosts=[], active=[],
                  stopped=[], errors={}, locks=held([ROOT/"owner2.lock", ROOT/"running2.lock",
                                                   TOP/"go2-gen2-gpu2.lock"]))
    candidates = {}
    for path in sorted(ROOT.glob("v2-*/intent.json")):
        folder = path.parent
        try:
            bound = intent(folder)
            if bound is None:
                continue
            job, evidence = bound
            if process(folder, evidence, supervisor=True):
                report["hosts"].append([folder.name, "worker", evidence["pid"]])
            if (folder/"pid.json").exists():
                runner = json.loads(_bytes(folder/"pid.json"))
                if process(folder, runner):
                    report["hosts"].append([folder.name, "runner", runner["pid"]])
            for trial in job["trials"]:
                for item in targets(folder, trial):
                    candidates.setdefault(item.name, []).append(item)
        except Exception as exc:
            report["errors"][folder.name] = str(exc)
    ids = {t.cid:t.name for choices in candidates.values() for t in choices if t.cid}
    for name, cid in live().items():
        if cid in ids and ids[cid] != name:
            report["errors"][ids[cid]] = "registered ID changed container name"
            continue
        if name not in candidates:
            continue
        try:
            choices = candidates[name]
            require(len(choices) == 1, "ambiguous container ownership")
            item = choices[0]
            require(item.cid == cid, "live ID missing from immutable resource record")
            report["active"].append([item.folder.name, item.trial, cid])
            if release:
                stop(item)
                report["stopped"].append(cid)
            else:
                confirm(item)
        except Exception as exc:
            report["errors"][name] = str(exc)
    report["clear"] = not any(report[k] for k in ("active", "hosts", "locks", "errors"))
    return report


def monitor():
    """Let the ordinary supervisor finish first. Observe the post-stop state twice."""
    window()
    # The clock itself blocks admission. STOP2 is local to this lane.
    marker = ROOT/"STOP2"
    if not marker.exists():
        with marker.open("x"):
            pass
    if time.time() < LIMIT + 15:
        time.sleep(LIMIT+15-time.time())
    quiet = 0
    while time.time() < END-5:
        try:
            report = audit(release=True)
            quiet = quiet + 1 if report["clear"] else 0
            print(json.dumps(report, sort_keys=True), flush=True)
            if quiet == 2:
                return True
        except Exception as exc:
            quiet = 0
            print(json.dumps({"clear":False, "error":str(exc)}), flush=True)
        time.sleep(5)
    return False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scheduler", type=Path)
    parser.add_argument("--release", action="store_true")
    args = parser.parse_args()
    require(args.scheduler.resolve(strict=True) == ROOT and TOP.resolve(strict=True) == TOP,
            "incorrect study root")
    if not args.release:
        print(json.dumps(audit(), sort_keys=True), flush=True)
        return
    window()
    # Do not take the supervisor's lane lock or the experiment's GPU reservation.
    fd = os.open(ROOT/"fence2.lock", os.O_RDONLY | os.O_CREAT | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "r") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not monitor():
            raise SystemExit("GPU2 study closeout unverified")


if __name__ == "__main__":
    main()
