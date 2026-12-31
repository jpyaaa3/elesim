"""First recorded failure vs physical exposure on matched public panels. No scoring changes."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import json
import numpy as np


def checked(path, expected):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != expected:
        raise ValueError(f"source changed {path}")
    return json.loads(raw)


def leg_motion(u):
    if not u.any():
        return "stand"
    x, y, turn = np.sign(u).astype(int)
    return ("W" if x>0 else "S" if x<0 else "") + ("A" if y>0 else "D" if y<0 else "") + (
        "Q" if turn>0 else "E" if turn<0 else "")


def longest(mask):
    changes = np.diff(np.r_[False, mask, False].astype(int))
    return int((np.flatnonzero(changes<0)-np.flatnonzero(changes>0)).max(initial=0))


def clock(row, z):
    r, phases = z["rows"], z["robust_phase"]
    case = json.loads(str(z["case"]))
    if (case["split"] != "screen" or case["scene"] != row["scene"]
            or r.shape != (len(phases)+1,59) or len(phases) != row["ticks"]
            or not np.array_equal(r[:, 0], np.arange(len(r))) or not np.isfinite(r).all()):
        raise ValueError("wrong input clock")
    bad = row["first_violation"] or {}
    k = bad.get("tick", len(phases))
    if not 0 <= k <= len(phases):
        raise ValueError("invalid failure clock")
    at = max(0,k-1)
    if bad.get("reason") == "tilt" and not np.isclose(
            np.max(abs(r[k,4:6]))-bad["limit_deg"], bad["excess_deg"]):
        raise ValueError("wrong measured tilt")
    movement = np.flatnonzero(r[:k,56:59].any(axis=1))
    if not len(movement):
        raise ValueError("no command")
    last = int(movement[-1])
    release = last+1 if last<at else None
    axis = "pitch" if abs(r[k,5]) > abs(r[k,4]) else "roll"
    rear = (r[:,12:14] <= 5.).all(1)
    contacts = z.get("domain_contacts", np.empty((0,3), dtype=int))
    terrain = case.get("gen2_terrain",{})
    stops = []
    for t in np.flatnonzero((phases[1:] == "decel") & (phases[:-1]=="walk"))+1:
        end = min(int(t)+24, k)
        if end>t:
            stops.append(dict(start=int(t), command=leg_motion(r[t-1,56:59]),
                after_ticks=int(end-t), rear_loss=longest(rear[t+1:end+1]),
                release_pitch=float(r[t,5]), peak_pitch=float(np.max(abs(r[t+1:end+1,5])))))
    return dict(ok=row["passed"], first=bad, steps=len(phases), fault=row["fault"],
        tilt_axis=axis if bad.get("reason")=="tilt" else None,
        attitude_deg=r[k,4:6].tolist(), last_request=leg_motion(r[last,56:59]),
        stop_age_ticks=k-release if release is not None else None, stops=stops,
        prior_rear_gap_ticks=longest(rear[:k]), front_contact_ticks=[
            int(t)+1 for t,i,j in contacts if {i,j} in ({4,30},{10,30})][:1],
        tracking_error_ratio=row["arm"]["worst_tracking_ratio"],
        payload=row["arm"]["payload_kg"], mode=row["arm"]["mode"],
        terrain=terrain.get("kind"), slope=terrain.get("slope_deg"),
        roughness=terrain.get("amplitude_mm"), original=row["evidence"]["hash"],
        gpu=row["evidence"]["gpu"], checkpoint=row["checkpoint"])


def collect(base, pins):
    sources = {f"v2-control{v}{g}{i}" for v in (1036,1048) for g in (1,2)
               for i in range(4 if v==1036 else 3)}
    if set(pins) != {("v2-replay1057/" if int(n[-1])>=2 else "")+n+"/scores.json" for n in sources}:
        raise ValueError("unexpected cohort")
    items = {}
    for path, pin in pins.items():
        panel = checked(base/path, pin)
        if not panel["public"] or panel["sealed"] or panel["promote"]:
            raise ValueError("non-public panel")
        for scene, row in panel["records"]["parent"].items():
            ev = row["evidence"]
            if ev["job"][:-2] != Path(path).parent.name[3:] or Path(ev["name"]).name != ev["name"]:
                raise ValueError("unexpected worker")
            f = base.parent/"go2-gen2-v2-field413"/("jobs-"+ev["job"])/"optimized/work/trials/results"/(ev["name"]+".npz")
            if sha256(f.read_bytes()).hexdigest() != ev["hash"]:
                raise ValueError("changed source trajectory")
            with np.load(f, allow_pickle=False) as z:
                result = clock(row,z)
            items[str(panel["seed"])+"-"+scene] = result
    if len(items) != 192:
        raise ValueError("incomplete public pairs")
    return dict(pins=pins, records=items, promote=False)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    for name in ("base","pins","out"):
        cli.add_argument(name, type=Path)
    args = cli.parse_args()
    records = collect(args.base.resolve(strict=True),json.loads(args.pins.read_bytes()))
    with args.out.open("x") as f:
        json.dump(records, f, sort_keys=True, allow_nan=False)
