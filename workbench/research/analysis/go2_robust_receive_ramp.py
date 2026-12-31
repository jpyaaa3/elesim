"""Development-only comparison on pinned training draws and public controls."""
from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np

from .go2_robust_acceptance_contribution import contrast
from .go2_robust_acceptance_registry import checked_path, fingerprint, read, require
from .go2_robust_acceptance_trials import check_condition, rescore
from .go2_robust_pitch_relief import capture, SCORES
from .go2_robust_retry_guard import SCORES as WQ
from .go2_robust_retry_release import outgoing
from .go2_robust_training_audit import replay
from .go2_robust_training_sensors import _check

TRAIN = "eb0de9dfac1183f63bc2eff0484716e3706837a05af6291bb13a4e86d65f8300"
# Include every triggered training pair plus a pair already admitted at release.
SLOTS = ((0,4),(0,11),(0,29),(0,55),(0,60),(0,61),(1,2),(1,61),(1,66),(1,69))


def sources(root):
    f = root/"xb01"
    log = checked_path(f,"logs/xb01.outputs",TRAIN)
    files = dict(line.split()[::-1] for line in log.read_text().splitlines())
    for block, slot in SLOTS:
        for side in range(2):
            p = f"results/dr-1216201-b{block}-p{slot}-s{side}.npz"
            yield checked_path(f,p,files[p])
    for j, sha in (("xf01",WQ),("xf03",SCORES)):
        data = read(checked_path(root/j,"checks/domains.json",sha))
        for row in data["rows"]:
            if row["condition"] not in ("domain-6-WQ-control","domain-6-WQ-active","domain-3-WE-active"):
                continue
            for role in ("off","dr","nominal"):
                path = "results/"+row["condition"]+"--"+role+".npz"
                yield checked_path(root/j,path,row["scores"][role]["sha256"])


def plan(root):
    result = []
    for p in sources(root):
        with np.load(p,allow_pickle=False) as z:
            c = json.loads(str(z["case"]))
        require(c["split"] in ("development","train") and c["key"] in ("WE","WQ")
                and c["suite"] == "E2" and c["boot"] and not c.get("switch")
                and c["event_stop"]["swing_window"]==6 and c["event_stop"]["power"]==4.5
                and c.get("training_limit",c["n"]+220)==c["n"]+220, "unexpected exposure")
        # Keep both original experimental draws including their signs. They
        # identify the input state and cannot be reported as inference results.
        case = {k:v for k,v in c.items() if k not in ("branch","training_limit") and not k.startswith("train_")}
        actor = dict(c["robust"],path="/trial/plans/"+Path(c["robust"]["path"]).name)
        case.update(split="development", robust=actor, name="ramp-"+p.stem, receive_ramp=True)
        check_condition(c,case)
        result.append(case)
    require(len(result)==len({x["name"] for x in result})==29, "unmatched controls")
    return result


def receiver(row, feet):
    if outgoing(row,feet) is not None:
        return None
    x,y = np.cos(row[5]),np.sin(row[5])
    if row[10]*x+row[11]*y < .5:
        return None
    pos = row[40:].reshape(4,3)
    d = (pos[:,0]-row[0])*x + (pos[:,1]-row[1])*y - feet[:,0]
    loads = row[6:10]
    for behind,ahead in (([0,3],[1,2]),([1,2],[0,3])):
        if (np.all(d[behind]<0) and np.all(d[ahead]>0) and np.all(loads[behind]>5)
                and loads[behind].sum()>=.4*loads.sum() and loads[ahead].min()<=5):
            return ahead
    return None


def verify(z, n, feet):
    r = z["receive_trace"]
    count = len(z["write"])-n
    require(r.shape==(count,6) and count>=25 and np.isfinite(r).all(),"missing ramp")
    s = z["domain_sensed"][n:-1]
    stamp = z["sensor_timestamp"][n:-1,1]
    ages = np.arange(count)
    np.testing.assert_array_equal(r[:,0],ages)
    np.testing.assert_array_equal(r[:,1],stamp)
    require(np.all(np.diff(r[:,5])<=1.e-12) and r[0,5]==1. and not r[24:,5].any(),
            "brake sped up or exceeded 240 ms")
    pair = receiver(s[0],feet)
    np.testing.assert_array_equal(r[:,2],np.full(count,int(pair is not None)))
    if pair is None:
        np.testing.assert_array_equal(r[:,4],r[:,5])
        require(not r[:,3].any(),"inactive change")
        return None
    require(int(z["release_offset"])==0,"conflict with accepted release")
    loads = s[:7,6:10]
    hit = (loads[:,pair].min(axis=1)>5) & (loads[:,pair].sum(1)>=.4*loads.sum(1))
    fresh = hit[1:] & (np.diff(stamp[:7])>0)
    end = int(np.argmax(fresh)+1) if fresh.any() else 6
    np.testing.assert_array_equal(r[:,3],np.minimum(ages,end))
    remain = np.maximum(0,24-ages)
    u = np.where(ages<=end,remain/24.,(1.-end/24.)*(remain/(24-end))**(4.5*(1.-end/24.)))
    np.testing.assert_allclose(r[:,5],u,rtol=0,atol=1.e-12)
    np.testing.assert_allclose(r[:,4],(remain/24.)**4.5,rtol=0,atol=1.e-12)
    return dict(pair=pair,wait=end,received=bool(fresh.any()))


def by_assembly(root, job):
    from ..experiments.go2_robust_domain import model_key
    mass, count = {"xp09": (4.5,26), "xp10": (4.725,3)}[job]
    cases, originals = zip(*[(c,p) for c,p in zip(plan(root),sources(root),strict=True)
                             if model_key(c)==(mass,0.,0.)],strict=True)
    require(len(cases)==count,"missing assembly cases")
    return list(cases), originals


def audit(folder):
    root = folder.parent
    cases, originals = by_assembly(root,folder.name)
    path = folder/"plans"/(folder.name+".json")
    require(read(path)==cases,"changed command roster")
    sha = fingerprint(path)
    with np.load(folder/"src/home_gait/loaded_stand.npz",allow_pickle=False) as z:
        stand = dict(z)
    output = []
    for c,old in zip(cases,originals,strict=True):
        trial = folder/"results"/(c["name"]+".npz")
        actor = checked_path(folder,"plans/"+Path(c["robust"]["path"]).name,c["robust"]["sha256"])
        with np.load(old,allow_pickle=False) as a,np.load(trial,allow_pickle=False) as b:
            base,changed = dict(a),dict(b)
        require(str(changed["plan_hash"])==sha,"different registration")
        result = dict(name=c["name"],exploratory="explore" in c["robust"])
        for role,file,raw in (("base",old,base),("ramp",trial,changed)):
            condition = json.loads(str(raw["case"])) if role=="base" else c
            info = _check(raw,condition,learned=True,off=c.get("ablate")=="off")
            error = replay(raw,condition,actor,stand["feet"])
            motion = rescore(file,c,stand,c.get("ablate",role))
            require(motion["independent"] and motion["solver_free"],"solver dependence")
            result[role] = dict(sha256=fingerprint(file),replay=error,sensors=info,motion=motion,
                                passed=motion["status"]=="PASS" and not info["issues"], **capture(raw,c["n"]))
        gate = verify(changed,c["n"],stand["feet"])
        effect = contrast(base,changed,role="ramp")
        k = effect["first_write"]
        if gate is None:
            for field in ("rows","write","stages","fault","landing_log","robust_targets"):
                np.testing.assert_array_equal(base[field],changed[field])
        else:
            require(k is not None and k>c["n"] and k%2==0 and effect["first_response"] is not None
                    and effect["first_response"]>k, "unexplained physical change")
            for field in ("rl_clock","rl_sensors","robust_feedback","robust_policy_raw"):
                np.testing.assert_array_equal(base[field][:k+1],changed[field][:k+1])
            np.testing.assert_array_equal(base["robust_targets"][:k+1,:26],changed["robust_targets"][:k+1,:26])
        output.append(dict(result,effect=effect,gate=gate))
    return output


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("folder",type=Path)
    folder = cli.parse_args().folder
    rows = audit(folder)
    (folder/"checks/ramp.json").write_text(json.dumps(rows,indent=2,allow_nan=False)+"\n")
    for row in rows:
        print(row["name"],row["gate"],row["effect"]["first_write"],
              [(row[k]["rear_unloaded32"],round(row[k]["peak_forward_mm"],1),row[k]["passed"])
               for k in ("base","ramp")])
    if folder.name == "xp10" and (folder.parent/"xp09/checks/ramp.json").is_file():
        from .go2_robust_ramp_pairs import write_comparison
        write_comparison(folder.parent)
