"""Summarize four D100 replays and check the complete sampled parking trajectories."""
import argparse
import json
from pathlib import Path

import numpy as np


def load(folder, mode, seed):
    stem = folder / f"{mode}-{seed}"
    lines = stem.with_suffix(".log").read_text().splitlines()
    metrics = json.loads(next(line.removeprefix("TICK_METRICS ") for line in lines
                              if line.startswith("TICK_METRICS ")))
    passed = next(line for line in lines if line.startswith("PASS "))
    with np.load(stem.with_suffix(".npz")) as data:
        path = data["trajectory"]
        ticks = data["tick_ms"]
    # Each 40 ms sample describes the phase until the following sample.
    phase = np.searchsorted(path[:, 0], np.arange(len(ticks)), side="right") - 1
    assert phase.min() >= 0
    walk = ticks[path[phase, 10].astype(bool)]
    brake = path[path[:, 11] == 1][0]
    trim = path[path[:, 12] == 1][0]
    return path, dict(walk_p50_ms=float(np.median(walk)), walk_p95_ms=float(np.percentile(walk, 95)),
                      walk_ticks=len(walk), under_10=int((walk < 10).sum()), parking_s=metrics["wall_s"],
                      brake_tick=int(brake[0]), arrival_tick=int(path[-1, 0]),
                      brake_to_trim_mm=float(np.linalg.norm(trim[1:3] - brake[1:3]) * 1000),
                      arrival_mm=float(passed.split("residual_mm ")[1].split()[0]),
                      arrival_deg=float(passed.split("yaw_deg ")[1]), samples=len(path))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    options = parser.parse_args()
    summary = {}
    for seed in (42, 43):
        baseline, before = load(options.results, "before", seed)
        updated, after = load(options.results, "after", seed)
        summary[seed] = dict(before=before, after=after, trajectory_equal=np.array_equal(baseline, updated))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
