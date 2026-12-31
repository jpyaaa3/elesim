"""Paired braking and first-swing diagnoses on exposed AQ noise streams."""
from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np

from .go2_compound_audit import measured_stop
from .go2_robust_acceptance_registry import fingerprint, read, require
from .go2_robust_acceptance_trials import reference as stand_reference, stand_window
from .go2_robust_training_audit import delivered, replay
from ..experiments import go2_robust_context as ctx


def first(mask):
    indices = np.flatnonzero(mask)
    return int(indices[0]) if indices.size else None


def metrics(raw, release, reference):
    rows = raw["rows"]
    fault = str(raw["fault"])
    require(len(rows) == release+221 or (fault and len(rows) < release+221),
            "incomplete trial without fault")
    require(len(rows) == len(raw["write"])+1, "unpaired motor and state")
    hold = 0
    if len(rows) == release+221:
        ref = stand_reference(raw, json.loads(str(raw["case"])), reference)
        ready = measured_stop(rows[release+1:], ref)
        result, issues = stand_window(ready, release)
        hold = result["final_hold"]
    else:
        issues = [(len(rows)-1, fault)]
    roll = abs(rows[:, 4])
    choices = raw["rl_options"]
    placements = choices[choices[:, 1] == 4]
    timing = []
    for option in placements:
        tick = int(option[0])
        timing.append(dict(tick=tick, phase=str(raw["robust_phase"][tick]),
                           roll_deg=float(rows[tick, 4]), rr_N=float(rows[tick, 13]),
                           rr_next_N=float(rows[tick+1, 13])))
    return dict(fault=fault, max_roll_deg=float(roll.max()), first_over_10=first(roll>10),
                placements=timing, hold=hold, stand_issues=issues)


def registered_channel(folder):
    plans = {
        "aq01": (4, "1e09a2a69e9eb784d7c888e79d823b545a182a126497e4945d02c0337b073005"),
        "aq02": (3, "f50c54665587bf5564450a1cc5c27fbcf2ceb18309fb3cd245fed69a7f6112b1"),
    }
    require(folder.name in plans, "unregistered AQ development plan")
    channel, digest = plans[folder.name]
    require(fingerprint(folder/"plans"/(folder.name+".json")) == digest,
            "changed AQ development plan")
    return channel


def evaluate(folder):
    plan = folder/"plans"/(folder.name+".json")
    channel = registered_channel(folder)
    controls = {}
    if channel == 3:
        prior = folder.parent/"aq01"
        registered_channel(prior)
        for trial in read(prior/"plans/aq01.json"):
            path = prior/"results"/(trial["name"]+".npz")
            with np.load(path, allow_pickle=False) as old:
                opts = old["rl_options"]
                if opts[opts[:,1] == 4][0,2] == 0:
                    controls[trial["name"]] = path
        require(len(controls) == 6, "missing unmodified first placement")
    original = folder.parent/"ct01"
    scenarios = read(original/"plans/ct01.json")
    with np.load(folder/"src/home_gait/loaded_stand.npz", allow_pickle=False) as z:
        ref = dict(z)
    records, results = {}, []
    for case in read(plan):
        spec = case["robust"]
        version = int(Path(spec["path"]).stem[-1])
        slot = spec["noise"]-1216201000
        require(slot in (0, 9, 42) and version in (0, 1) and spec["explore"] == channel
                and spec["occurrence"] == 0, "not the registered action")
        source = scenarios[2*slot]
        fixed = {k:v for k,v in source.items() if k not in (
            "name","branch","train_block","train_reserve","train_budget","train_slot","robust")}
        require(case == dict(fixed, name=case["name"], boot=True, robust=spec),
                "changed command or physical input")
        p = folder/"plans"/Path(spec["path"]).name
        expected = (original/"checks/walk/dr-1216201-v1.npz" if version else
                    original/"plans/initial.npz")
        require(fingerprint(p) == spec["sha256"] == fingerprint(expected), "changed actor")
        actor, critic, step = ctx.load(p, spec["sha256"])
        require(step == version, "wrong update")
        path = folder/"results"/(case["name"]+".npz")
        with np.load(path, allow_pickle=False) as data:
            raw = dict(data)
        require(json.loads(str(raw["case"])) == case and str(raw["plan_hash"]) == fingerprint(plan),
                "unregistered input")
        delivered(raw, case)
        error = replay(raw, case, p, ref["feet"])
        data = ctx.credit(raw, actor, critic)
        key = version, slot
        pair = records.setdefault(key, [])
        pair.append((case, data, raw, error, fingerprint(path)))
    require(set(records) == {(v, k) for k in (0,9,42) for v in (0,1)}, "missing pair")
    for (version, slot), pair in sorted(records.items()):
        require(len(pair)==2 and {c[0]["robust"]["sign"] for c in pair} == {-1,1},
                "missing signed trial")
        effects = []
        _, discarded = ctx.matched([(c,d) for c,d,*_ in pair], effects=effects)
        a, b = (r[2] for r in pair)
        length = min(len(a["write"]),len(b["write"]))
        tick = first((a["write"][:length,7:] != b["write"][:length,7:]).any(1))
        motion = first((a["rows"][:length+1,1:56] != b["rows"][:length+1,1:56]).any(1))
        require(motion is None or (tick is not None and motion > tick), "unpaired physical origin")
        if channel == 3:
            require(tick == 366 and motion == 367 and bool(effects), "missing brake intervention")
        for case, data, raw, error, sha in pair:
            selected = None if data["empty"] else int(data["options"][int(data["experiment"][0]),2])
            # The late steer change in slot 42 makes its original trajectory
            # different even with an initial actor and no early placement.
            replicated = version == 0 and slot in (0,9) and selected == 0
            if replicated:
                with np.load(original/"results"/(scenarios[2*slot]["name"]+".npz"),
                             allow_pickle=False) as old:
                    for field in ("write","rows","fault"):
                        np.testing.assert_array_equal(raw[field], old[field])
            if channel == 3:
                opts = raw["rl_options"]
                require(not opts[opts[:,1] == 4,2].any(), "placement intervention during braking")
                if selected == 0:
                    (control,) = [p for name,p in controls.items()
                                  if name.startswith(f"probe-v{version}-p{slot}-")]
                    with np.load(control, allow_pickle=False) as old:
                        for field in ("write","rows","fault"):
                            np.testing.assert_array_equal(raw[field], old[field])
                    replicated = True
            results.append(dict(version=version, slot=slot, selected=selected, sha256=sha,
                                effect=bool(effects), discarded=discarded, replicated=replicated,
                                motor=tick, motion=motion, replay_error=error,
                                **metrics(raw, case["n"], ref)))
    return results


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    folder = parser.parse_args().folder
    results = evaluate(folder)
    name = "brake.json" if folder.name == "aq02" else "placement.json"
    (folder/"checks"/name).write_text(json.dumps(results, allow_nan=False, indent=2)+"\n")
    for r in results:
        print(r["version"], r["slot"], r["selected"], r["motor"], r["motion"],
              round(r["max_roll_deg"], 2), r["hold"], r["fault"])
