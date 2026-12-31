"""Verify one public 1186 late hind landing job against its two frozen controls.

Run as a module with --base BASE --out FILE v2-control118610 or v2-control118620.
Load windows use the physical frame preceding the first positive shift and the
next two frames. The original and changed windows share the same absolute ticks.
"""
from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path
import time

import numpy as np

from ..support import go2_gen2_deadline_late_bearing as bearing
from . import go2_gen2_deadline_panel_report as panel
from . import go2_gen2_deadline_transfer_pairs as pairs
from .go2_gen2_deadline_all_stops_pairs import physical_prefix


JOBS = {"v2-control118610": 226101, "v2-control118620": 226102}
STUDY = "late-m2impact"
FROZEN = "c7298b916ac379efd49cec996e952914e56437a61c6bbe0b9e20a613ae8a426d"
require = pairs.require


def verified(base, name, seed):
    kit, queue = base / name, base / "v2-deadline968" / name
    frozen = pairs.read(base / "v2-frozen1186/inputs.json", FROZEN)
    require(frozen["study"] == STUDY and frozen["input_only"] is True and frozen["promote"] is False
            and frozen["refs"] == {k[10:]: v for k, v in pairs.REFERENCE_PINS.items()}, "wrong frozen inputs")
    bounds = frozen["seeds"][str(seed)]
    result = pairs.read(queue / "result.json")
    job = pairs.read(queue / "job.json", result["request"])
    trials = [name[3:] + suffix for suffix in ("b0", "b1")]
    require(result["code"] == 0 and job["trials"] == trials, name)
    rows = panel.verified(base, name, seed, STUDY, result["review"])
    pins = {}
    for line in pairs.contents(kit / "review.ok", result["review"]).decode().splitlines():
        pin, filename = line.split(maxsplit=1)
        path = Path(filename)
        require(path.parent in (kit, Path(".")) and path.name not in pins, filename)
        pairs.contents(kit / path.name, pin)
        pins[path.name] = pin
    require(set(pins) == {"scores.json", "files.sha256", "registration.json", "stage.sha256", "acquisition.ok"}
            and job["pin"] == pins["files.sha256"], name)
    registration = pairs.read(kit / "registration.json")
    require(registration["core"] == name and registration["roles"] == "controls"
            and registration["seed"] == seed and registration["board"] == 1 and registration["study"] == STUDY
            and registration["source"] == pins["stage.sha256"] and registration["groups"] ==
            dict(zip(trials, ("m2impact-weak", "m2impact-new"))), "wrong late bearing registration")
    require(rows.keys() == pairs.ROLES.keys() and rows["parent"].keys() == rows["off"].keys(), name)
    hashes = set()
    for role, cases in rows.items():
        require(Counter(r["evidence"]["job"] for r in cases.values()) == dict.fromkeys(trials, 16), role)
        for scene, row in cases.items():
            ev = row["evidence"]
            expected = bounds[registration["groups"][ev["job"]]]
            require(ev["gpu"] == pairs.GPU and ev["name"].startswith(pairs.ROLES[role] + "-")
                    and expected["count"] == 32 and expected["role"] == registration["role"]
                    and ev["code"] == expected["code"] and ev["plan"] == expected["plan"]
                    and Path(ev["name"]).name == ev["name"] and ev["hash"] not in hashes
                    and row["scene"] == scene and row["updates"] == 10 and isinstance(row["fault"], str)
                    and all(type(row[k]) is bool for k in pairs.FLAGS), (role, scene))
            hashes.add(ev["hash"])
    return result["review"], rows


def stop_clock(case, z, ticks):
    """A pending restart request is compatible with a stopped position servo."""
    n = len(z["write"])
    commanded = z["robust_feedback"][:, :3]
    require(np.array_equal(commanded, z["rows"][:-1, 56:59]), "different external command")
    phase, position = z["robust_phase"], z["write"][:, 1]
    require(np.all(position[ticks] == 1) and not np.isin(phase[ticks], ("walk", "decel")).any()
            and not z["trace"][ticks, :3].any(), "late correction outside stopped position control")
    if not case.get("gen2_restart"):
        require(not commanded[ticks].any() and np.all(ticks >= case["n"] + 24), "not a final stop")
        return {}
    dispatch = z["gen2_dispatch"]
    require(dispatch.shape == (n, 6) and np.isfinite(dispatch).all()
            and np.array_equal(dispatch[:, 0], np.arange(n)) and not (dispatch[:, 1] % 1).any()
            and np.array_equal(dispatch[:, 3:], z["trace"][:, :3]), "invalid restart clock")
    pauses = {k: next_tick for (k, request), (next_tick, _) in zip(case["switch"], case["switch"][1:])
              if not np.any(request)}
    origins = {}
    for tick in ticks:
        age = int(dispatch[tick, 1])
        start = int(tick) - age
        require(age >= 24 and (start in pauses or start == case["n"]) and not commanded[start].any()
                and np.array_equal(dispatch[start:tick+1, 1], np.arange(age+1))
                and not dispatch[tick, 2:].any(), "fresh CTS during correction")
        if commanded[tick].any():
            require(start in pauses and pauses[start] <= tick < case["n"], "unexpected pending command")
            waiting = slice(pauses[start], tick+1)
            require(np.all(position[waiting] == 1) and not dispatch[waiting, 2:].any()
                    and not np.isin(phase[waiting], ("walk", "decel")).any(), "not waiting for restart")
        origins[int(tick)] = start
    return origins


def load_window(frames, tick, leg):
    """A truncated window is unknown beyond the last recorded sample."""
    support = frames[tick:tick+3, 10+leg]
    other = frames[tick:tick+3, 10+(leg ^ 1)]
    require(np.isfinite(support).all() and np.isfinite(other).all(), "invalid physical loads")
    def two(start):
        return bool(np.all(support[start:start+2] > 5.)) if len(support) >= start+2 else None
    return dict(load_N=support.tolist(), opposite_load_N=other.tolist(),
                opposite_unsupported=(other <= 5.).tolist(), confirmed_two_ticks=two(0),
                next_two_loaded=two(1))


def compare_traces(a, b, case, role, scenes):
    pairs.audit_targets(a, role)
    pairs.audit_targets(b, role)
    require("cts_late_bearing" not in a and "cts_taper" not in b and "cts_transfer_guard" not in b,
            "mixed intervention")
    bearing.verify(case, b, (STUDY, scenes, None))
    log = b["cts_late_bearing"]
    ticks = np.unique(log[:, 0].astype(int))
    origins = stop_clock(case, b, ticks)
    trigger = int(ticks[0]) if ticks.size else None
    writer = pairs.first_output(a, b, trigger)
    physical_prefix(a, b, case, trigger)
    # State and delivered observations at k precede the write at k.
    for key in ("rows", "write", "robust_phase", "robust_feedback", "robust_policy_raw",
                "rl_sensors", "robust_targets", "gen2_dispatch"):
        if key == "gen2_dispatch" and key not in a and key not in b:
            continue
        stop = None if trigger is None else trigger + int(key not in ("write", "robust_targets"))
        require(np.array_equal(a[key][:stop], b[key][:stop]), (key, trigger))
    if trigger is not None:
        require(np.array_equal(a["robust_targets"][trigger, :26], b["robust_targets"][trigger, :26]),
                "different actor or control mode at trigger")
    old, new, feedback = a["rows"], b["rows"], b["robust_feedback"]
    events = []
    for row in log[log[:, 2] == 1]:
        tick, leg, _, step, swing = map(int, row[:5])
        events.append(dict(tick=tick, leg=("RL", "RR")[leg-2], step=step, swing_ticks=swing,
                           stop_tick=origins.get(tick, case["n"]), waiting_restart=bool(feedback[tick, :3].any()),
                           delivered_load_N=float(row[5]), extra_m=float(row[9]),
                           before=load_window(old, tick, leg), after=load_window(new, tick, leg)))
    return dict(trace=len(log), active_ticks=len(ticks), release=case["n"], writer=writer, events=events,
                first_phase=str(b["robust_phase"][trigger]) if trigger is not None else None,
                last_trigger=int(ticks[-1]) if ticks.size else None,
                peak_extra_m=float(log[:, 9].max(initial=0.)))


def compare(field, role, old, new, scenes):
    left, right = old["evidence"], new["evidence"]
    require(all(left[k] == right[k] for k in ("name", "engine")) and left["hash"] != right["hash"]
            and all(old[k] == new[k] for k in ("scene", "key", "checkpoint", "role")), left["name"])
    with pairs.source(field, old) as a, pairs.source(field, new) as b:
        case = json.loads(str(a["case"]))
        require(case == json.loads(str(b["case"])) and case["split"] == "screen" and case["boot"] is True
                and case["scene"] == old["scene"] and case["name"] == left["name"]
                and case.get("ablate") == ("off" if role == "off" else None), left["name"])
        for z, row in ((a, old), (b, new)):
            require(len(z["write"]) == row["ticks"] and str(z["fault"]) == row["fault"]
                    and str(z["rl_checkpoint"]) == row["checkpoint"] == case["robust"]["sha256"]
                    and int(z["rl_updates"]) == 10 and str(z["plan_hash"]) == row["evidence"]["plan"]
                    and case["n"] == row["stop"]["release"], "unmatched physical evidence")
        detail = compare_traces(a, b, case, role, scenes)
    values = {k: [old[k], new[k]] for k in pairs.FIELDS}
    if detail["writer"]["first"] is None:
        require(all(x == y for x, y in values.values()), "changed without output")
    return dict(name=left["name"], key=old["key"], hashes=[left["hash"], right["hash"]], **detail, **values)


def review(base, name):
    base = Path(base).resolve(strict=True)
    seed = JOBS[name]
    digest, new = verified(base, name, seed)
    field = base.parent / "go2-gen2-v2-field413"
    refs, originals = {}, {r: {} for r in pairs.ROLES}
    for original, plant, group in pairs.JOBS.values():
        if plant != seed:
            continue
        refs[original], old = pairs.verified(base, original, seed, group)
        for role, rows in old.items():
            require(rows.keys().isdisjoint(originals[role]), "duplicate original scene")
            originals[role].update(rows)
    scenes = set(originals["parent"])
    require(len(scenes) == 32 and all(originals[r].keys() == new[r].keys() == scenes for r in pairs.ROLES),
            "unpaired scene")
    records = {role: {s: compare(field, role, originals[role][s], row, scenes) for s, row in rows.items()}
               for role, rows in new.items()}
    summary = {role: pairs.summarize(rows.values()) for role, rows in records.items()}
    summary["total"] = pairs.summarize(row for rows in records.values() for row in rows.values())
    return dict(state="compared", name=name, study=STUDY, seed=seed, review=digest, reference_reviews=refs,
                records=records, summary=summary, promote=False)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=JOBS)
    parser.add_argument("--base", type=Path, default=Path.cwd().parent)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--wait-seconds", type=int, default=0)
    args = parser.parse_args()
    if args.wait_seconds < 0:
        parser.error("negative wait")
    base = args.base.resolve(strict=True)
    receipt = base / "v2-deadline968" / args.name / "result.json"
    deadline = time.monotonic() + args.wait_seconds
    while not receipt.is_file():
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            print(json.dumps(dict(state="pending", name=args.name, promote=False)))
            return 2
        time.sleep(min(remaining, 15))
    result = review(base, args.name)
    payload = json.dumps(result, sort_keys=True, allow_nan=False)
    with (args.out or Path(args.name + ".json")).open("x") as stream:
        stream.write(payload)
    print(json.dumps(dict(state=result["state"], name=args.name, summary=result["summary"], promote=False)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
