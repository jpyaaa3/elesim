"""Sample a specific local container install after the two video streams arrive."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import json
import os
from pathlib import Path
import subprocess
import sys
import time


HERE = Path(__file__).resolve().parent
ROLES = ("sim", "ui", "pilot")


def run(prefix, system, out, duration):
    manifest = json.loads((prefix / "install-ownership.json").read_bytes())
    registration = json.loads((prefix / "instances" / system / "state.json").read_bytes())
    if Path(manifest["prefix"]) != prefix or registration["system_id"] != system:
        raise ValueError("expected local registration and prefix")
    env = os.environ.copy()
    env.pop("DOCKER_HOST", None)
    network = json.loads((prefix / "install-state.json").read_bytes())["container_network"]
    env["DOCKER_CONTEXT"] = network["docker_context"]
    engine = subprocess.check_output(["docker", "info", "--format", "{{.ID}}"], env=env, text=True)
    if not network["docker_engine_id"] or network["docker_engine_id"] != engine.strip():
        raise RuntimeError("unexpected Docker engine")
    selection = ["docker", "ps", "--no-trunc", "--filter",
                 "label=io.elesim.install_uuid=" + manifest["install_uuid"],
                 "--filter", "label=io.elesim.system_id=" + system, "--format", "{{.ID}}"]
    ids = subprocess.check_output(selection, env=env, text=True).split()
    if not ids:
        raise RuntimeError("no matching running containers")
    fmt = ('{{.Id}} {{.Image}} {{.State.StartedAt}} {{.RestartCount}} '
           '{{index .Config.Labels "io.elesim.role"}} {{index .Config.Labels "io.elesim.endpoint_id"}}')
    lines = subprocess.check_output(["docker", "inspect", "-f", fmt, *ids], env=env, text=True)
    roles = {}
    for line in lines.splitlines():
        cid, image, start, restarts, role, endpoint = line.split()
        if endpoint == "coturn":
            continue
        if role in roles or role not in ROLES or not any(
            e["role"] == role and e["endpoint_id"] == endpoint for e in registration["endpoints"]
        ):
            raise RuntimeError("unexpected live endpoint")
        roles[role] = dict(id=cid, started=start, restarts=int(restarts), image=image, endpoint=endpoint)
    if set(roles) != set(ROLES):
        raise RuntimeError(f"missing roles: {set(ROLES) - set(roles)}")
    out.mkdir(parents=True, mode=0o700, exist_ok=False)
    meta = dict(system=system, roles=roles, release_key=registration["release_key"],
                viewer=registration.get("viewer", False), start=time.time())
    (out / "meta.json").write_text(json.dumps(meta))
    for role in ROLES:
        print(role, roles[role]["id"][:12], roles[role]["started"], flush=True)
    with ExitStack() as stack:
        jobs = {}

        def launch(name, command, source=None):
            stdin = stack.enter_context((HERE / source).open("rb")) if source else subprocess.DEVNULL
            stdout = stack.enter_context((out / (name + ".jsonl")).open("xb"))
            stderr = stack.enter_context((out / (name + ".err")).open("xb"))
            jobs[name] = subprocess.Popen(command, stdin=stdin, stdout=stdout, stderr=stderr, env=env)

        for role in ROLES:
            launch(role, ["docker", "exec", "-i", roles[role]["id"], "python3", "-B", "-", str(duration)],
                   "role_stats.py")
        launch("display", [sys.executable, "-B", str(HERE / "xdamage.py"), str(duration), "--raw"])
        launch("frames", ["docker", "exec", "-i", roles["sim"]["id"], "python3", "-B", "-", str(duration),
                          "--raw"], "monitor.py")
        launch("telemetry", ["docker", "exec", "-i", roles["pilot"]["id"], "bash", "-c",
                             'source /opt/ros/humble/setup.bash && source /opt/elesim/ros/install/setup.bash && exec python3 -B - "$@"',
                             "--", roles["sim"]["endpoint"], roles["pilot"]["endpoint"], str(duration),
                             "--timeout", "15"], "listen.py")

        def wait(item):
            name, child = item
            try:
                return name, child.wait(timeout=duration + 55)
            except subprocess.TimeoutExpired:
                child.terminate()
                return name, child.wait(timeout=10)

        with ThreadPoolExecutor(max_workers=len(jobs)) as pool:
            status = dict(pool.map(wait, jobs.items()))
        meta.update(status=status, end=time.time())
        (out / "meta.json").write_text(json.dumps(meta))
        print("sampling", status, flush=True)
    for role, info in roles.items():
        with (out / (role + ".log")).open("xb") as sink:
            subprocess.run(["docker", "logs", "--timestamps", "--since", info["started"], info["id"]],
                           env=env, stdout=sink, stderr=subprocess.STDOUT, check=True, timeout=20)
    return int(any(status.values()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prefix", type=Path)
    parser.add_argument("system")
    parser.add_argument("out", type=Path)
    parser.add_argument("--seconds", type=int, choices=range(1, 3601), metavar="N", default=60)
    args = parser.parse_args()
    os.umask(0o077)
    raise SystemExit(run(args.prefix.resolve(), args.system, args.out, args.seconds))
