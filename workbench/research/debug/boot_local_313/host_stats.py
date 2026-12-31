"""Record WSL-wide Linux counters each second, plus optional WSL GPU metrics."""

import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path
import subprocess
import time


def host():
    row = {"t": time.time(), "monotonic": time.monotonic()}
    with open("/proc/stat") as file:
        row["ticks"] = list(map(int, file.readline().split()[1:9]))
    with open("/proc/meminfo") as file:
        for line in file:
            key, val, *_ = line.split()
            if key[:-1] in {"MemTotal", "MemAvailable", "SwapTotal", "SwapFree"}:
                row[key[:-1]] = int(val)
    with open("/proc/vmstat") as file:
        for line in file:
            key, val = line.split()
            if key in {"pswpin", "pswpout", "pgmajfault", "oom_kill"}:
                row[key] = int(val)
    for resource in ("cpu", "io", "memory"):
        path = Path("/proc/pressure") / resource
        if path.exists():
            for line in path.read_text().splitlines():
                key = resource + "_" + line.split()[0]
                row[key] = int(line.split("total=")[-1])
    return row


def sample(path, seconds, stop):
    os.umask(0o077)
    with ExitStack() as stack:
        data = stack.enter_context((path / "linux.jsonl").open("x", buffering=1))
        gpu = stack.enter_context((path / "gpu.csv").open("x"))
        errors = stack.enter_context((path / "gpu.err").open("x"))
        try:
            proc = subprocess.Popen(
                ["nvidia-smi", "--query-gpu=timestamp,utilization.gpu,memory.used,memory.total,"
                 "power.draw,temperature.gpu", "--format=csv,nounits", "-l", "1"],
                stdin=subprocess.DEVNULL, stdout=gpu, stderr=errors)
        except FileNotFoundError as exc:
            print(exc, file=errors)
            proc = None
        start = time.monotonic()
        try:
            for n in range(seconds + 1):
                time.sleep(max(0, start + n - time.monotonic()))
                print(json.dumps(host()), file=data)
                if stop and stop.exists():
                    break
        finally:
            if proc is not None:
                proc.terminate()
                proc.wait(timeout=5)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--stop", type=Path)
    parser.add_argument("--seconds", type=int, default=3600)
    args = parser.parse_args()
    if not 0 < args.seconds <= 14400:
        parser.error("expected up to four hours")
    args.path.mkdir(mode=0o700, parents=True, exist_ok=False)
    sample(args.path, args.seconds, args.stop)
