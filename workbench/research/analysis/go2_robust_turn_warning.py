"""Compare delivered pitch and a short causal forecast on disclosed training only."""
from argparse import ArgumentParser
from pathlib import Path
import json
from types import SimpleNamespace

import numpy as np

from .go2_robust_acceptance_registry import checked_path, fingerprint, read, require

AGES = (8, 12, 16, 20, 24)
JOBS = ("xb01","xb02","xc01","xc02","xc03","xc04")


def estimate(feedback, clock, release, k):
    """Constant pitch rate over the remaining time to release + 240 ms."""
    age = k-release
    require(age in AGES and len(feedback) == len(clock) == k+1, "history boundary")
    stamp = int(clock[k,3])
    require(k-2 <= stamp <= k, "invalid IMU age")
    roll, pitch = feedback[k,3:5]
    wy, wz = feedback[k,10:12]
    rate = np.cos(roll)*wy - np.sin(roll)*wz
    result = np.rad2deg([pitch, pitch + .01*(release+24-stamp)*rate])
    require(np.isfinite(result).all(), "invalid prediction")
    return dict(age=age, lag=k-stamp, pitch=result[0], forecast=result[1])


def alternatives(z, k, first, proposed):
    """Reconstruct the controller's tripod margins at proposal, before actual lift."""
    from ..experiments.go2_repair_finish import RepairFinish
    sensed = z["domain_sensed"]
    entry = int(z["entry"])
    require(0 <= entry <= k, "missing stop entry")
    yaw = sensed[entry,5]
    speed = sensed[entry,10:12] @ [np.cos(yaw), np.sin(yaw)]
    state = SimpleNamespace(attitude=sensed[entry,3:6], front_ticks=10 if speed>.10 else 12,
                            done=[first])
    r = sensed[k]
    sample = SimpleNamespace(loads=r[None,6:10], feet=r[40:].reshape(1,4,3),
                             pos=r[None,:3], world_velocity=r[None,10:13])
    margins = {}
    for i in range(4):
        if i == first:
            continue
        m = RepairFinish._support(state, sample, i)
        if i == proposed:
            require(m >= 0., "ineligible proposal")
        margins[i] = None if np.isneginf(m) else float(m*1000)
    return dict(opp_mm=margins[3-first], front_possible=any(
        margins[i] is not None and margins[i] >= 0. for i in (0,1) if i != first),
        loads=r[6:10].tolist(), proposal=proposed)


def second_step(z, n):
    """Use the actual step-one admission, excluding rejected zero-weight proposals."""
    loads, stages, logs = z["domain_sensed"][:,6:10], z["stages"], z["landing_log"]
    legs = ("FL","FR","RL","RR")
    decisions = []
    for row in logs:
        k, stamp, prior, leg, step, mask, fresh, allowed = map(int, row[:8])
        if mask.bit_count() != 1 or step != 1 or not allowed:
            continue
        first = mask.bit_length()-1
        require(n < k < len(stages) and first in range(4) and leg in range(4) and first != leg
                and fresh == 1 and prior < stamp <= k, "invalid second step")
        require(k > 0 and stages[k] == stages[k-1] == "place_"+legs[leg]
                and "place_"+legs[first] in stages[n:k-1], "stage mismatch")
        require(z["sensor_timestamp"][k,1] == stamp and np.delete(loads[k],leg).min() > 5.
                and row[10] > 5., "unconfirmed second step")
        decisions.append(dict(margins=alternatives(z,k-1,first,leg), first=legs[first], second=legs[leg], age=k-n,
                              opposite=leg == 3-first, same_end=first//2 == leg//2))
    require(len(decisions) <= 1, "multiple second steps")
    return decisions[0] if decisions else None


def trace(z, case):
    n = case["n"]
    feedback, clocks = z["robust_feedback"], z["rl_clock"]
    truth, sensor = z["rows"], z["domain_sensed"]
    require(len(feedback) == len(truth)-1 and len(feedback) > n+24, "missing brake")
    np.testing.assert_array_equal(clocks,z["sensor_timestamp"][:-1])
    np.testing.assert_allclose(feedback[:,3:12],sensor[:-1, [3,4,5,10,11,12,13,14,15]],rtol=0,atol=1.e-7)
    stamps = clocks[:,3]
    require(stamps.dtype.kind in "iu" and (np.diff(stamps)>=0).all()
            and ((np.arange(len(stamps))-stamps >= 0) & (np.arange(len(stamps))-stamps <= 2)).all(),
            "invalid sensor history")
    np.testing.assert_allclose(feedback[:,3:6],np.deg2rad(truth[stamps,4:7]),rtol=0,atol=1.e-7)
    np.testing.assert_allclose(feedback[:,9:12],truth[stamps,17:20]+z["domain_gyro_noise"][:-1],
                               rtol=0,atol=1.e-7)
    points = [estimate(feedback[:k+1], clocks[:k+1], n, k) for k in (n+t for t in AGES)]
    proposals = [row for row in z["landing_log"] if int(row[5]).bit_count()==1 and row[4]==0]
    first_try = None
    if proposals:
        row = proposals[0]
        first_try = alternatives(z,int(row[0]),int(row[5]).bit_length()-1,int(row[3]))
    return dict(samples=points, truth24=float(truth[n+24,5]), transfer=second_step(z,n),
                first_try=first_try)


def report(folder):
    require(folder.name in JOBS, "training batches only")
    meta = read(folder/"checks/training.json")
    hashes = {p:h for h,p in map(str.split,(folder/"logs"/(folder.name+".outputs")).read_text().splitlines())}
    source = "results/"+meta["role"]+".json"
    log = read(checked_path(folder,source,hashes[source]))
    trials = [x for b in log for x in b["trajectories"]]
    rows = []
    for x, audit in zip(trials,meta["trials"],strict=True):
        require(x["name"]==audit["case"] and x["fault"]==audit["fault"], "different audit")
        if audit["command"] not in ("WE","WQ") or x["budget_cut"]:
            continue
        name = "results/"+x["name"]+".npz"
        require(x["sha256"]==hashes[name],"different trace")
        with np.load(checked_path(folder,name,x["sha256"]),allow_pickle=False) as z:
            c = json.loads(str(z["case"]))
            require(c["split"]=="train" and c["key"]==audit["command"] and c["name"]==x["name"]
                    and str(z["fault"])==x["fault"],"wrong trial")
            rows.append(dict(name=x["name"], command=c["key"], fault=x["fault"], **trace(z,c)))
    require(rows, "empty cohort")
    return rows


def public(folder):
    require(folder.name in ("xf03","xv04","xe08","xv08"), "expected public development data")
    name = "domain-3-WE-active"
    meta, = [x for x in read(folder/"checks/domains.json")["rows"] if x["condition"]==name]
    results = []
    for role in ("off","nominal","dr"):
        path = checked_path(folder,"results/"+name+"--"+role+".npz",meta["scores"][role]["sha256"])
        with np.load(path,allow_pickle=False) as z:
            c = json.loads(str(z["case"]))
            require(c["key"]=="WE" and c["name"]==path.stem and c["split"]=="development"
                    and str(z["plan_hash"])==fingerprint(folder/"plans"/(folder.name+".json")),
                    "unexpected public condition")
            results.append(dict(name=c["name"], command="WE", fault=str(z["fault"]), **trace(z,c)))
    return results


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    folder = parser.parse_args().folder
    rows = report(folder) if folder.name in JOBS else public(folder)
    (folder/"checks/turn-warning.json").write_text(json.dumps(rows,indent=1,allow_nan=False)+"\n")
