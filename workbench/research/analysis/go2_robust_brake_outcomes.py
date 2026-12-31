"""Distinguish a sign reversal in reward from a changed physical training outcome."""
from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path

import numpy as np

from .go2_robust_acceptance_contribution import contrast
from .go2_robust_acceptance_registry import checked_path, read, require
from .go2_robust_acceptance_trials import rescore
from .go2_robust_brake_transfer import samples, REPORTS, XB, DECISIONS


def initial_brake(z, n):
    """Measure 240 ms displacement and final speed on the release-time heading."""
    states = z["rows"][n:n+25]
    targets = z["robust_targets"][n:n+24]
    if len(states)<25:
        return None
    require(len(targets)==24 and not targets[:,1].any(), "expected force control until landing")
    v = z["rows"][n-1,56:58]
    require(np.linalg.norm(v)>0 and not states[:,56:59].any(), "expected one moving release")
    yaw = np.deg2rad(states[0,6])
    c,s = np.cos(yaw),np.sin(yaw)
    axis = np.array([[c,-s],[s,c]]) @ (v/np.linalg.norm(v))
    return dict(distance_mm=float((states[-1,1:3]-states[0,1:3])@axis*1000),
                speed_mps=float(states[-1,14:16]@axis),pitch_deg=float(abs(states[1:,5]).max()),
                rear_loss_ms=int((states[1:,12:14].max(axis=1)<=5.).sum())*10)


def analyze(root, job):
    examples, info = samples(root,job)
    by_noise = {r["noise"]:r for r in examples}
    directory = root/job
    report = (checked_path(directory,"checks/first-update-replay.json",XB[job]) if job in XB
              else checked_path(directory,"checks/training.json",REPORTS[job]))
    files = read(report)["files"]

    def path(rel):
        return checked_path(directory,rel,files[job+"/"+rel])

    with np.load(path("src/home_gait/loaded_stand.npz"),allow_pickle=False) as z:
        stand = dict(z)
    observations = {}
    for c in read(path("plans/"+job+".json")):
        spec = c["robust"]
        i = spec["noise"]
        if i not in by_noise:
            continue
        prefix = "results/"+c["name"]
        with np.load(path(prefix+".credit.npz"),allow_pickle=False) as z:
            index, = z["experiment"]
            option = z["options"][index]
        chosen = int(option[2])
        trial = path(prefix+".npz")
        pair = observations.setdefault(i,{})
        require(chosen not in pair and c["key"]==by_noise[i]["cmd"]
                and option[0]>=c["n"] and spec["explore"] in (3,4,5,6), "mismatched draw")
        motion = rescore(trial,c,stand,"training")
        pair[chosen] = (trial,dict(name=c["name"],passed=motion["status"]=="PASS",
                                     reason=motion["reason"],fault=motion["fault"],
                                     stable=motion.get("stable_tick"),tick=int(option[0]),
                                     release=c["n"],sha=files[job+"/"+prefix+".npz"]))
    rows = []
    for i,r in by_noise.items():
        (left,a),(right,b) = (observations[i][j] for j in (0,1))
        with np.load(left,allow_pickle=False) as x,np.load(right,allow_pickle=False) as y:
            left_raw,right_raw = dict(x),dict(y)
            effect = contrast(left_raw,right_raw,role="training")
            if DECISIONS[r["head"]%len(DECISIONS)] == "brake":
                a["initial"] = initial_brake(left_raw,a["release"])
                b["initial"] = initial_brake(right_raw,b["release"])
        k = effect["first_write"]
        require(k is not None and k>=a["tick"]==b["tick"] and
                (effect["first_response"] is None or effect["first_response"]>k), "effect precedes motor")
        rows.append(dict(noise=i,cmd=r["cmd"],head=r["head"],channel=DECISIONS[r["head"]%len(DECISIONS)],
                         gain=r["gain"],off=a,on=b,pass_delta=int(b["passed"])-int(a["passed"]),
                         motor=k,response=effect["first_response"]))
    return dict(info=info,rows=rows,changes=dict(Counter(x["pass_delta"] for x in rows)))


def order_effect(a,b):
    previous = {r["noise"]:r for r in a["rows"]}
    pairs = [(previous[r["noise"]],r) for r in b["rows"] if r["noise"] in previous]
    require(len(pairs)>0 and all((x["head"],x["cmd"],x["off"]["release"])==
                                 (y["head"],y["cmd"],y["off"]["release"]) for x,y in pairs),
            "different action or release")
    flips = [(x,y) for x,y in pairs if x["gain"]*y["gain"] < 0]
    return dict(pairs=len(pairs),reward_flip=len(flips),
                pass_flip=sum(x["pass_delta"]*y["pass_delta"]<0 for x,y in pairs),
                reward_flip_with_pass_change=sum(bool(x["pass_delta"] or y["pass_delta"]) for x,y in flips),
                reward_flip_median_weaker_gain=float(np.median([min(abs(x["gain"]),abs(y["gain"]))
                                                               for x,y in flips])) if flips else None)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("root",type=Path)
    root = cli.parse_args().root
    results = {j:analyze(root,j) for j in ("xb01","xb02","xc01","xc02")}
    summary = {name:order_effect(results[a],results[b]) for name,a,b in
               [("dr_order","xc01","xb01"),("nominal_order","xc02","xb02"),("domain","xb01","xb02")]}
    print(summary,{j:item["changes"] for j,item in results.items()})
    (root/"checks/brake-outcomes.json").write_text(
        json.dumps(dict(summary=summary,results=results),indent=2,allow_nan=False)+"\n")
