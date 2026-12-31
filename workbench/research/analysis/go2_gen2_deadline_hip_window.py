"""Extract causal fore-hip observations from the public qualification replays only."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

import numpy as np


COHORTS = ("103610", "103611", "113410", "113411", "104810", "104811", "104820",
           "104821", "108710", "108720")


def scores(root, key):
    if key not in COHORTS:
        raise ValueError("unknown readback cohort")
    sub = root / "v2-replay1094" if key.startswith("1087") else root
    return sub / ("v2-control" + key) / "scores.json"


def pin(path):
    return sha256(path.read_bytes()).hexdigest()


def summarize(z, row):
    phases, state = z["robust_phase"], z["rows"]
    obs = z["robust_feedback"]
    n = len(phases)
    contacts = z["domain_contacts"]
    if (state.shape != (n+1, 59) or obs.shape != (n, 52) or row["ticks"] != n
            or not np.isfinite(obs).all() or not np.isfinite(state).all()
            or not np.array_equal(state[:, 0], np.arange(n+1))
            or contacts.ndim != 2 or contacts.shape[1] != 3):
        raise ValueError("unexpected motor clock")
    case = json.loads(str(z["case"]))
    if (case["scene"] != row["scene"] or case["split"] != "screen" or "gen2_terrain" in case
            or not case["boot"] or case["name"] != row["evidence"]["name"]):
        raise ValueError("non-public, terrain, or mismatched source")
    links = ["floor", *z["links"].tolist()]
    if [links[i] for i in (4, 10, 30)] != ["FL_hip", "FR_hip", "plate"]:
        raise ValueError("unrecognized flat link layout")
    windows = []
    for leg, idx in enumerate((4, 10)):
        hits = sorted({int(t) for t, i, j in contacts if {i, j} == {idx, 30}})
        side = 1 - 2 * leg
        # All near-limit intervals include six preceding samples, even if
        # feedback is delayed or the original hip guard already intervened.
        active = (phases == "walk") & (side * obs[:, 16 + leg] >= .34)
        gated = np.zeros(n, dtype=bool)
        for k in np.flatnonzero(active):
            gated[max(0, k - 6):k + 7] = True
        history = np.flatnonzero(gated)
        phases_here = phases[history]
        series = np.column_stack((history, phases_here == 'walk',
            side * obs[history, 16+leg], side * obs[history, 28+leg], obs[history, 12+leg],
            side * state[history, 20+leg], side * state[history+1, 20+leg],
            side * z["robust_targets"][history, 38+leg]))
        windows.append(dict(leg=leg, hits=hits, walking_hits=[t for t in hits if phases[t] == "walk"],
                            samples=series.tolist()))
    return windows


def collect(root, pins, out):
    field = root.parent / "go2-gen2-v2-field413"
    if set(pins) != set(COHORTS):
        raise ValueError("missing public pin")
    data = {}
    for key in COHORTS:
        path = scores(root, key)
        if pin(path) != pins[key]:
            raise ValueError("different original review " + key)
        panel = json.loads(path.read_bytes())
        if (not panel["public"] or panel["sealed"] or panel["promote"]
                or set(panel["records"]) != {"off", "parent"}):
            raise ValueError("unverified review")
        for role, records in panel["records"].items():
            if len(records) != 16:
                raise ValueError("incomplete panel")
            for scene, row in records.items():
                ev = row["evidence"]
                name, job = ev["name"], ev["job"]
                if not job.startswith("control"+key+"b") or Path(name).name != name:
                    raise ValueError("wrong public worker")
                path = field / ("jobs-" + job) / "optimized/work/trials/results" / (name + ".npz")
                if pin(path) != ev["hash"]:
                    raise ValueError("changed frame data")
                with np.load(path, allow_pickle=False) as z:
                    series = summarize(z, row)
                data[key+"-"+name] = dict(source=key, scene=scene, role=role, passed=row["passed"],
                    raw=ev["hash"], fault=row["fault"], first=row["first_violation"], windows=series)
    if len(data) != 32*len(COHORTS):
        raise ValueError("duplicate trial")
    with out.open("x") as f:
        json.dump(dict(pins=pins, records=data, promote=False), f, sort_keys=True, allow_nan=False)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("base", type=Path)
    cli.add_argument("pins", type=Path)
    cli.add_argument("out", type=Path)
    args = cli.parse_args()
    collect(args.base.resolve(strict=True), json.loads(args.pins.read_bytes()), args.out)
