"""Read memory and CPU of one Docker PID namespace without process arguments."""

import json
import os
from pathlib import Path
import sys
import time


def snapshot(group=None):
    out = {}
    for path in Path("/proc").glob("[0-9]*"):
        if int(path.name) == os.getpid():
            continue
        try:
            fields = (path / "stat").read_text().rsplit(")", 1)[1].split()
            if group is not None and int(fields[2]) != group:
                continue
            memory = {line.split(":")[0]: int(line.split()[1])
                      for line in (path / "smaps_rollup").read_text().splitlines() if " kB" in line}
            out[(path.name, int(fields[19]))] = {
                "cpu_ticks": int(fields[11]) + int(fields[12]),
                "threads": int(fields[17]),
                "pss": memory["Pss"],
                "swap": memory.get("SwapPss", memory.get("Swap", 0)),
                "rss": memory["Rss"],
            }
        except (OSError, KeyError, IndexError, ValueError):
            continue
    return out


def main(duration, group=None):
    hz = os.sysconf("SC_CLK_TCK")
    t = start = time.monotonic()
    before = snapshot(group)
    for n in range(1, duration + 1):
        time.sleep(max(0, start + n - time.monotonic()))
        sample = snapshot(group)
        now = time.monotonic()
        rate = (now - t) * hz
        rows = {}
        for k, row in sample.items():
            diff = row["cpu_ticks"] - before.get(k, {}).get("cpu_ticks", 0)
            rows[k[0]] = {**row, "cores": round(diff / rate, 4)}
        if not rows:
            raise RuntimeError("could not read role memory via smaps_rollup")
        total = {key: sum(r[key] for r in rows.values()) for key in ("cores", "pss", "swap", "rss", "threads")}
        print(json.dumps({"wall": time.time(), "elapsed": now - start, "pids": rows, **total}), flush=True)
        t, before = now, sample


if __name__ == "__main__":
    main(int(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else None)
