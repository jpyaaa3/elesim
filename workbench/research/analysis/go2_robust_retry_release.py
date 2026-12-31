"""Public deceleration study. Recheck the same diagonal for up to two ticks."""
from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np

from .go2_robust_acceptance_contribution import contrast
from .go2_robust_acceptance_registry import checked_path, fingerprint, read, require
from .go2_robust_acceptance_trials import rescore
from .go2_robust_pitch_relief import capture, plan as public
from .go2_robust_pitch_training import deterministic, sources, compare_arrays
from .go2_robust_training_audit import replay
from .go2_robust_training_sensors import _check


def plan(root):
    controls = [deterministic(parent, 0) for _, parent, _ in sources(root)]
    controls.extend(row for row in public(root) if row["pitch_relief"] == 0)
    rows = []
    for i, c in enumerate(controls):
        c = c.copy()
        del c["pitch_relief"]
        require(c["split"] == "development" and c["event_stop"]["swing_window"] == 6
                and c["event_stop"]["verify_departure"] and c["key"] in ("WE", "WQ"),
                "not an exposed turn")
        for retry in ([False, True] if i%2 == 0 else [True, False]):
            name = c["name"].replace("pitch-", "receive-").replace("--base", "--retry" if retry else "--base")
            rows.append(dict(c, name=name, retry_release=retry))
    require(len(set(r["name"] for r in rows)) == len(rows) == 18, "unexpected roster")
    return rows


def assembly_cases(root, job):
    from ..experiments.go2_robust_domain import model_key
    mass, count = {"xp11": (4.5,6), "xp12": (4.725,12)}[job]
    rows = [c for c in plan(root) if model_key(c)==(mass,0.,0.)]
    require(len(rows)==count,"missing release controls")
    return rows


def outgoing(obs, feet):
    axis = np.array([np.cos(obs[5]), np.sin(obs[5])])
    ahead = (obs[40:].reshape(4,3)[:,:2]-obs[:2]) @ axis - feet[:,0]
    fore = int(np.argmin(ahead[:2]))
    departing = [fore, 3-fore]
    receiving = [1-fore, 2+fore]
    loads = obs[6:10]
    if (obs[10:12]@axis >= .5 and loads[fore] > 5 and loads[receiving].min() > 5
            and ahead[departing].max() < 0 < ahead[receiving].min()
            and loads[receiving].sum() >= .4*loads.sum()):
        return departing
    return None


def offset(raw, feet, n, retry):
    sensed = raw["domain_sensed"][n:n+7]
    stamp = raw["sensor_timestamp"][n:n+7, 1]
    require(len(sensed) == len(stamp) == 7 and np.all(np.diff(stamp)>=0), "bad sensor history")
    for t in range(3 if retry else 1):
        if t and stamp[t] == stamp[t-1]:
            continue
        pair = outgoing(sensed[t], feet)
        if pair is not None:
            free = (sensed[t:,6:10][:,pair] <= 5).all(axis=1)
            hit = np.flatnonzero(free[1:] & free[:-1])
            return t, int(t+hit[0]+1) if len(hit) else 6
    return None, 0


def check_pair(base, changed, n, admission):
    result = contrast(base, changed, role="retry_release")
    k = result["first_write"]
    if k is None:
        for field in ("rows","write","stages","fault","release_offset"):
            np.testing.assert_array_equal(base[field], changed[field])
    else:
        require(admission in (1,2) and k >= n+admission and result["first_response"] is not None
                and result["first_response"] > k, "not a causal recheck")
        for field in ("robust_feedback","rl_clock","rl_sensors","robust_policy_raw"):
            np.testing.assert_array_equal(base[field][:k+1], changed[field][:k+1])
        a,b = [x["robust_targets"][k] for x in (base,changed)]
        require(np.array_equal(a[:26],b[:26]) and not np.array_equal(a[26:38],b[26:38]),
                "expected a base command change only")
    return result


def audit(folder, *, registration=plan, controls=None):
    root = folder.parent
    cases = registration(root)
    path = folder/"plans"/(folder.name+".json")
    require(read(path)==cases, "unregistered plan")
    sha = fingerprint(path)
    old = controls if controls is not None else {f"receive-p{i}--base":p for i, _, p in sources(root)}
    with np.load(folder/"src/home_gait/loaded_stand.npz", allow_pickle=False) as z:
        stand = dict(z)
    output = []
    for i in range(0,len(cases),2):
        runs, records = {}, {}
        for case in cases[i:i+2]:
            name = case["name"]
            key = case["retry_release"]
            actor = checked_path(folder,"plans/"+Path(case["robust"]["path"]).name,case["robust"]["sha256"])
            trial = folder/"results"/(name+".npz")
            with np.load(trial,allow_pickle=False) as z:
                raw = dict(z)
            require(str(raw["plan_hash"])==sha, "different plan")
            info = _check(raw,dict(case,boot=True),learned=True,off=case.get("ablate")=="off")
            err = replay(raw,case,actor,stand["feet"])
            timing,delay = offset(raw,stand["feet"],case["n"],key)
            require(int(raw["release_offset"]) == delay, "unexplained delay")
            motion = rescore(trial,case,stand,case.get("ablate","retry" if key else "base"))
            require(motion["independent"] and motion["solver_free"],"solver dependence")
            if name in old:
                with np.load(old[name],allow_pickle=False) as ref:
                    compare_arrays(ref,raw)
            runs[key] = raw
            records[key] = dict(name=name, sha256=fingerprint(trial), admission=timing, delay=delay,
                                replay=err, sensors=info, motion=motion, **capture(raw,case["n"]),
                                passed=motion["status"]=="PASS" and not info["issues"])
        effect = check_pair(runs[False],runs[True],case["n"],records[True]["admission"])
        output.append(dict(base=records[False],retry=records[True],effect=effect))
    return output


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    folder = parser.parse_args().folder
    rows = audit(folder,registration=lambda root: assembly_cases(root,folder.name))
    (folder/"checks/retry.json").write_text(json.dumps(rows,indent=2,allow_nan=False)+"\n")
    for row in rows:
        print(row["base"]["name"],row["effect"]["first_write"],
              [(row[k]["delay"],row[k]["rear_unloaded32"],row[k]["passed"]) for k in ("base","retry")])
