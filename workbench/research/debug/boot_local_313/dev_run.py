"""Time local source applications in the installation's development attachment.

The clock starts just before spawning the three processes. No service or
container launch is represented. Only the unmodified development roles run.
"""

from argparse import ArgumentParser
from contextlib import ExitStack
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import threading
import time

import yaml


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
BASE = ROOT / "workbench/evidence/generated/boot-local-313"
ROLES = ("sim", "pilot", "ui")
XML = """<CycloneDDS><Domain Id="any">
<General><AllowMulticast>false</AllowMulticast></General>
<Discovery><ParticipantIndex>auto</ParticipantIndex>
<Peers><Peer address="127.0.0.1"/></Peers></Discovery>
</Domain></CycloneDDS>"""


def stamp():
    return datetime.now(timezone.utc).isoformat(timespec="microseconds").replace("+00:00", "Z")


def setup(cache, role):
    home = cache / role
    home.mkdir(mode=0o700, exist_ok=True)
    env = os.environ.copy()
    env.update(HOME=str(home), XDG_CACHE_HOME=str(home / "cache"),
               NUMBA_CACHE_DIR=str(home / "numba"), CUDA_CACHE_PATH=str(home / "cuda"),
               XDG_CONFIG_HOME=str(home / "config"), XDG_DATA_HOME=str(home / "data"),
               ELESIM_CACHE_NAMESPACE="clock313", ELESIM_UI_FRAME_STATS="1",
               PYTHONDONTWRITEBYTECODE="1", PYTHONUNBUFFERED="1",
               ROS_LOCALHOST_ONLY="1", ROS_DOMAIN_ID="74", ELESIM_SYSTEM_ID="clock313",
               ELESIM_DDS_NETWORK_INTERFACE="lo", RMW_IMPLEMENTATION="rmw_cyclonedds_cpp",
               CYCLONEDDS_URI=(cache / "loopback.xml").as_uri(),
               ELESIM_DDS_VENDOR_CONFIG=str(cache / "loopback.xml"))
    name = "default.yaml" if role == "ui" else "runtime.yaml"
    src = ROOT / "payload/config" / role / name
    data = yaml.safe_load(src.read_text())
    assert data["dds"]["security_profile"] == "trusted-network"
    data["dds"].update(system_id="clock313", domain_id=74, network_interface="lo",
                       vendor_config=str(cache / "loopback.xml"))
    dst = home / name
    dst.write_text(yaml.safe_dump(data, sort_keys=False))
    if role == "ui":
        for part in ("perception",):
            if not (home / part).exists():
                (home / part).symlink_to(src.parent / part, target_is_directory=True)
    cmd = [shutil.which("elesim-" + role), "--config" if role == "ui" else "--runtime-config", str(dst)]
    return env, cmd


def read(role, proc, dest, decoded):
    with dest.open("x", buffering=1) as f:
        for line in proc.stdout:
            print(stamp(), line.rstrip(), file=f)
            if role == "ui" and "[ui-webrtc]" in line and "frame=decoded size=1280x720" in line:
                for name in ("observer", "hand_eye_preview"):
                    if f"stream={name} " in line and name not in decoded:
                        decoded[name] = time.monotonic()
                        print("decoded", name, stamp(), flush=True)


def run(args):
    assert ROOT == Path.cwd() and Path("/.dockerenv").exists()
    output = BASE / args.name
    cache = BASE / ("dev-cache-" + args.cache)
    output.mkdir(mode=0o700)
    cache.mkdir(mode=0o700, exist_ok=args.reuse)
    if args.reuse and not (cache / "loopback.xml").exists():
        raise ValueError("no previous run")
    (cache / "loopback.xml").write_text(XML)
    settings = {r: setup(cache, r) for r in ROLES}
    processes = {}
    readers = []
    decoded = {}
    meta = dict(roles={}, system="clock313", startup="dev-processes", viewer=not args.headless)
    command = output / "command.jsonl"

    def record(event, value):
        with command.open("a") as f:
            print(json.dumps(dict(wall=time.time_ns(), mono=time.monotonic_ns(),
                                  stage="dev", event=event, msg=value)), file=f)

    def guard():
        exited = {role: p.poll() for role, p in processes.items() if p.poll() is not None}
        if exited:
            raise RuntimeError(f"applications exited {exited}")
        if (output / "stop").exists():
            raise RuntimeError("stop requested")
        memory = dict(line.split(":", 1) for line in Path("/proc/meminfo").read_text().splitlines())
        if int(memory["MemAvailable"].split()[0]) < 544 * 1024:
            raise RuntimeError("WSL available memory below 544 MiB")

    try:
        record("start", "")
        start = time.monotonic()
        for role in ROLES:
            env, cmd = settings[role]
            if role == "sim" and args.headless:
                cmd += ["--mode", "remote"]
            info = {"started": stamp()}
            proc = subprocess.Popen(cmd, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                    stderr=subprocess.STDOUT, start_new_session=True, text=True,
                                    encoding="utf-8", errors="replace")
            processes[role] = proc
            info["pid"] = proc.pid
            meta["roles"][role] = info
            thread = threading.Thread(target=read, args=(role, proc, output / (role + ".log"), decoded),
                                      daemon=True)
            thread.start()
            readers.append(thread)
        record("end", 0)
        (output / "meta.json").write_text(json.dumps(meta))
        print("apps launched", stamp(), flush=True)
        while len(decoded) < 2:
            guard()
            if time.monotonic() - start > 650:
                raise RuntimeError("no dual decode within 650 s")
            time.sleep(.25)
        print("both (monotonic s)", max(decoded.values()) - start, flush=True)
        until = time.monotonic() + 10
        while time.monotonic() < until:
            guard()
            time.sleep(.25)
        with ExitStack() as stack:
            probes = {}
            meta["start"] = time.time()

            def launch(key, script, *extra):
                out = stack.enter_context((output / (key + ".jsonl")).open("xb"))
                err = stack.enter_context((output / (key + ".err")).open("xb"))
                p = subprocess.Popen([sys.executable, "-B", str(HERE / script), *map(str, extra)],
                                     stdout=out, stderr=err, env=settings["pilot"][0])
                probes[key] = p
                stack.callback(p.terminate)

            for role, proc in processes.items():
                launch(role, "role_stats.py", args.seconds, proc.pid)
            launch("frames", "monitor.py", args.seconds, "--pid", processes["sim"].pid, "--raw")
            launch("telemetry", "listen.py", "sim-default", "pilot-main", args.seconds, "--dev-local")
            launch("display", "xdamage.py", args.seconds, "--raw")
            deadline = time.monotonic() + args.seconds + 35
            while any(p.poll() is None for p in probes.values()):
                guard()
                if time.monotonic() > deadline:
                    raise RuntimeError("sample timeout")
                time.sleep(.25)
            meta.update(end=time.time(), status={k: p.wait() for k, p in probes.items()})
            print(meta["status"], flush=True)
    finally:
        for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGKILL):
            for proc in processes.values():
                try:
                    os.killpg(proc.pid, sig)
                except ProcessLookupError:
                    pass
            until = time.monotonic() + 6
            while any(p.poll() is None for p in processes.values()) and time.monotonic() < until:
                time.sleep(.1)
            if all(p.poll() is not None for p in processes.values()):
                break
        for thread in readers:
            thread.join(2)
        meta["exits"] = {k: p.poll() for k, p in processes.items()}
        (output / "meta.json").write_text(json.dumps(meta))
        print("stopped", meta["exits"], flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("name")
    parser.add_argument("--cache", default="one")
    parser.add_argument("--reuse", action="store_true")
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--seconds", type=int, default=60)
    args = parser.parse_args()
    if not args.name.isalnum() or not args.cache.isalnum() or not 1 <= args.seconds <= 300:
        parser.error("expected alphanumeric identifiers and 1-300 seconds")
    os.umask(0o077)
    signal.signal(signal.SIGTERM, lambda sig, frame: sys.exit(143))
    run(args)
