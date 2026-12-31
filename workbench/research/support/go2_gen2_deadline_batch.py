"""Isolate independent public panel registrations before they enter the queue."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

from . import go2_gen2_deadline_supervisor as supervisor


def submit(script, slots, *, timeout=120):
    """Run one pinned registration per process. Never retry a physical job."""
    base = Path.cwd().parent
    root = base / "v2-deadline968"
    results = {}
    for slot, kit in slots.items():
        try:
            if not supervisor.LABEL.fullmatch(kit) or not kit.startswith("v2-"):
                raise ValueError("invalid kit")
            path = root / kit / "job.json"
            if not path.exists():
                subprocess.run([sys.executable, "-B", str(script), "register", slot],
                               check=True, timeout=timeout)
            job = supervisor.read(path)
            if (job["kit"] != kit or job["gpu"] != 1 or job["uuid"] != supervisor.GPU[1]
                    or job["require"] != ["v2-screen9941"]):
                raise ValueError("unexpected registration")
            supervisor.check(base / kit, "files.sha256", job["pin"])
            results[kit] = dict(state="registered", request=supervisor.pin(path))
        except (OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError) as exc:
            results[kit] = dict(state="registration_error", error=str(exc))
        print(json.dumps({kit: results[kit]}), flush=True)
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("plan", type=Path)
    parser.add_argument("pin")
    parser.add_argument("slots", nargs="+", help="registration slot=kit")
    args = parser.parse_args()
    if supervisor.pin(args.plan) != args.pin:
        parser.error("registration plan digest mismatch")
    slots = dict(item.split("=", 1) for item in args.slots)
    if len(slots) != len(args.slots) or len(set(slots.values())) != len(slots):
        parser.error("duplicate slot or kit")
    results = submit(args.plan, slots)
    return int(any(row["state"] != "registered" for row in results.values()))


if __name__ == "__main__":
    sys.exit(main())
