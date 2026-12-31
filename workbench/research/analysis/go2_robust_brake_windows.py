"""Locate signed yaw drift during the disclosed phase-6 W stop, including the last touchdown."""
import argparse
import csv
from pathlib import Path

import numpy as np

from .go2_robust_acceptance_registry import checked_path, read, require


def windows(name, yaw, loads, score):
    require(len(yaw) == 221 and loads.shape == (221, 4), "incomplete phase-6 stop")
    y = np.rad2deg(np.unwrap(np.deg2rad(yaw)))
    # _turns starts at the next cycle boundary after release at phase 6.
    net = np.diff(y[36::48])
    np.testing.assert_allclose(abs(net).max(), float(score["cycle_net_deg"]), atol=1e-5)
    bearing = np.flatnonzero(loads[84:, 2] > 5)
    row = dict(name=name, slip_mm=float(score["slip_mm"]), net_deg=abs(net).max(),
               rl_after84=int(bearing[0]+84) if len(bearing) else None,
               low_load_ticks=int(np.sum(loads.max(axis=1) <= 1)))
    for start, end in ((36,84), (84,132), (132,180), (84,91), (91,100), (100,110), (110,132)):
        row[f"yaw_{start}_{end}"] = y[end]-y[start]
    return row


def original(root):
    with (root/"straight.csv").open() as f:
        scores = {d["name"]: d for d in csv.DictReader(f) if d["key"] == "W" and not d["fault"]}
    series = {key: [] for key in scores}
    with (root/"100hz.csv").open() as f:
        for tick in csv.DictReader(f):
            if tick["name"] in scores:
                seq = series[tick["name"]]
                require(int(tick["t"]) == len(seq), "non-contiguous stop")
                seq.append([float(tick[k]) for k in ("yaw_offset_deg","FL_N","FR_N","RL_N","RR_N")])
    require(len(scores) == 158, "wrong W cohort")
    for name, score in scores.items():
        require(int(score["phase"]) == 6, "wrong phase")
        data = np.asarray(series[name])
        yield windows(name, data[:,0], data[:,1:], dict(score, slip_mm=score["max_slip_mm"]))


def swapped(root):
    for item in read(root/"checks/assessment.json"):
        if not item["score"]["completed"]:
            continue
        name = item["name"]
        path = checked_path(root, "results/"+name+".npz", item["sha256"])
        with np.load(path, allow_pickle=False) as z:
            rows = z["rows"][1452:]
        yield windows(name, rows[:,6], rows[:,10:14], item["score"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("--swap", action="store_true")
    args = cli.parse_args()
    rows = list((swapped if args.swap else original)(args.root))
    require(rows, "no completed W stops")
    with (args.root/"yaw_windows.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
