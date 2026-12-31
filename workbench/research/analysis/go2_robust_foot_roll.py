"""Flat landing diagnostic only. Never subtract rolling from the acceptance score."""
from argparse import ArgumentParser
import csv
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .go2_compound_score import stance_excursion
from .go2_robust_acceptance_registry import checked_path, require

FEET = ("FL", "FR", "RL", "RR")


def rolling(world):
    """Integral of omega cross upward radius, in mm, for a 22 mm sphere."""
    omega_dt = (world[1:] * world[:-1].inv()).as_rotvec()
    return np.vstack((np.zeros(2), np.cumsum(22.*omega_dt[:, [1, 0]]*[1., -1.], axis=0)))


def analyze(r, j, roll, *, straight=False):
    loaded = r[:, 10+j] > (1. if straight else 5.)
    xy = r[:, 44+3*j:46+3*j]*1000.
    start = np.maximum.accumulate(np.where(loaded & ~np.r_[False, loaded[:-1]], np.arange(len(r)), 0))
    delta = np.where(loaded[:, None], xy-xy[start], 0.)
    pure = np.where(loaded[:, None], roll-roll[start], 0.)
    dist = np.linalg.norm(delta, axis=1)
    residual = np.linalg.norm(delta-pure, axis=1)
    i = int(dist.argmax())
    if straight:
        from .go2_robust_straight import contact_travel
        reference = contact_travel(r[:, 10:14], r[:, 44:56].reshape(-1,4,3))
        np.testing.assert_allclose(dist, reference[:, j], atol=1.e-8, rtol=0)
    else:
        require(abs(dist[i]-stance_excursion(r)[j]) < 1.e-8, "centre score mismatch")
    t = next(iter(np.flatnonzero(dist > 10.)), None)
    return dict(foot=FEET[j], first=t, first_centre=None if t is None else dist[t],
                first_roll=None if t is None else np.linalg.norm(pure[t]),
                first_residual=None if t is None else residual[t], anchor=int(start[i]), peak=i, centre_mm=dist[i],
                roll_mm=np.linalg.norm(pure[i]), residual_mm=residual[i],
                peak_residual_mm=residual.max(), peak_residual_tick=int(residual.argmax()))


def reconstruct(z, n, *, straight=False, tail=220):
    rows = z["rows"]
    require(type(tail) is int and tail in (220, 300) and (not straight or tail == 220),
            "unknown braking clock")
    complete = len(rows) == n+tail+1
    require((complete or (straight and n < len(rows) < n+221 and str(z["fault"])))
            and np.isfinite(rows).all(), "incomplete trajectory")
    # Terrain audit expresses z relative to the local ground, film stores world z.
    centres = rows[:, 44:56].reshape(-1,4,3)
    if "terrain_world" in z:
        ground = z["terrain_ground"][n:]
        require(np.ptp(ground) < 1.e-5, "non-flat brake")
        actual = z["terrain_world"][:, 1:]
        np.testing.assert_allclose(centres[:, :, :2], actual[:, :, :2], atol=1.e-7, rtol=0)
        centres = actual
    body = Rotation.from_euler("xyz", rows[:, 4:7], degrees=True)
    for j, foot in enumerate(FEET):
        hip = Rotation.from_euler("x", rows[:, 20+j])
        swing = Rotation.from_euler("y", rows[:, 24+j]+rows[:, 28+j])
        world = body * hip * swing
        idx = list(z["links"]).index(foot+"_foot")
        samples = z["quat"][:, idx]
        logged = Rotation.from_quat(samples[:, [1, 2, 3, 0]])
        require(len(logged) == len(world[::4]), "missing film samples")
        err = (logged * world[::4].inv()).magnitude().max()
        require(err < 1.e-5, f"orientation mismatch {foot} {err}")
        centre = z["pos"][:, idx] + logged.apply([-.002, 0., 0.])
        np.testing.assert_allclose(centre, centres[::4, j], atol=1.e-6, rtol=0)
        yield dict(analyze(rows[n:], j, rolling(world[n:]), straight=straight), max_error_rad=err, fault=str(z["fault"]))


def terrain(root):
    with (root/"terrain/summary.csv").open() as stream:
        roster = list(csv.DictReader(stream))
    require(len({m["source"] for m in roster}) == len(roster) == 8, "missing terrain controls")
    for m in roster:
        file = checked_path(root, m["source"], m["source_sha256"])
        with np.load(file, allow_pickle=False) as z:
            n = int(m["release"])
            require(n == json.loads(str(z["case"]))["n"] and n > int(m["first_exit_tick"]),
                    "not a flat landing")
            for row in reconstruct(z, n):
                yield dict(axis=m["axis"], mode=m["config"], **row)


def forward(folder):
    manifest = (folder/"logs"/(folder.name+".outputs")).read_text().splitlines()
    for line in manifest:
        sha, name = line.split()
        if not name.endswith(".npz"):
            continue
        with np.load(checked_path(folder, name, sha), allow_pickle=False) as z:
            case = json.loads(str(z["case"]))
            require(case["suite"] == "R" and case["key"] == "W", "not R forward")
            for row in reconstruct(z, case["n"], straight=True):
                yield dict(source=name, **row)


def public(folder):
    with (folder/"inputs.csv").open() as stream:
        sources = [r for r in csv.DictReader(stream) if Path(r["file"]).stem.startswith("full-R-RFixed-W-")]
    with (folder/"straight.csv").open() as stream:
        compare = {r["name"]: r for r in csv.DictReader(stream) if r["key"] == "W"}
    require(len(sources) == len(compare) == 160 and
            {Path(r["file"]).stem for r in sources} == set(compare), "incomplete public W")
    for source in sources:
        file = checked_path(Path.cwd(), source["file"], source["sha256"])
        meta = compare[file.stem]
        with np.load(file, allow_pickle=False) as z:
            case = json.loads(str(z["case"]))
            require(case["name"] == file.stem and case["n"] == int(meta["release"]), "different release")
            rows = list(reconstruct(z, case["n"], straight=True))
            t = min((r["first"] for r in rows if r["first"] is not None), default=None)
            require(str(t if t is not None else "") == meta["first_slip_tick"], "different crossing")
            require(abs(max(r["centre_mm"] for r in rows)-float(meta["max_slip_mm"])) < 1.e-6,
                    "different maximum")
            for row in rows:
                yield dict(source=file.name, **row)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--forward", action="store_true")
    modes.add_argument("--public", action="store_true")
    args = parser.parse_args()
    root = args.root
    records = list(public(root) if args.public else forward(root) if args.forward else terrain(root))
    folder = root if args.public else root/("checks" if args.forward else "terrain")
    with (folder/"rolling.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=records[0])
        writer.writeheader()
        writer.writerows(records)
