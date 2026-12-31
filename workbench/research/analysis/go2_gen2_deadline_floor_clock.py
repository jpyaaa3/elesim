"""Offline decomposition of the base PD request at late hind touchdowns.

Only observed public events. All alternate requests are one-write calculations
on the measured pose. These are not simulated trajectories or contact forces.
"""
from argparse import ArgumentParser
from io import BytesIO
import json
from pathlib import Path
import sys
import numpy as np

if __package__:
    from . import go2_gen2_deadline_landing_clock as clock
else:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import go2_gen2_deadline_landing_clock as clock

require = clock.require
LANDING = "4993c73d27c1ec22c142fb191d2939608333604b78d34763b47d51e5dce2b820"
BRAKE = "af056e8933fa303be71daa79974747c1cd3f3e32da483b332de3e0a5cd68582a"
IK = "a8641794fff4c61071c5db114904561c2cdc80cc853cb72b59ac7c5096a55806"
STAND = "66f9c60c49e4184efc6c39d67ec5beceabe0044ec46b20a4f0f19790e77e7223"


def rotation(rpy):
    r, p, y = np.sin(rpy)
    a, b, c = np.cos(rpy)
    return np.array([[c*b, c*p*r-y*a, c*p*a+y*r],
                     [y*b, y*p*r+c*a, y*p*a-c*r], [-p,b*r,b*a]])


def angles(xyz, leg):
    left = 1 if leg % 2 == 0 else -1
    x, y, z = xyz - [.1934 if leg < 2 else -.1934, .0465*left, 0.]
    d = np.sqrt(max(1.e-6, y*y+z*z-.0955**2))
    flex = np.arccos(np.clip(np.hypot(x,d)/.426, 0., 1.))
    return np.array([np.arctan2(y,-z)-np.arctan2(.0955*left,d),
                     np.arctan2(-x,d)+flex, -2.*flex])


def geometry(ref, a, entry, leg):
    body = a["rows"][entry,1:4]
    obs = a["robust_feedback"][entry]
    v, yaw = obs[6:8], obs[5]
    direction = np.array([np.cos(yaw),np.sin(yaw)])
    extra = min(.03, max(0., v @ direction-.10)*np.sqrt(body[2]/9.81))
    center = np.r_[body[:2]+np.clip(.08*v,-.025,.025)+direction*extra, ref["body"][2]]
    level = rotation(np.r_[ref["rpy"][:2],yaw])
    target = center + level @ ref["feet"][leg]
    anchor = obs[40:52].reshape(4,3)[leg].copy()
    anchor[2] = target[2]
    return target, level.T @ (anchor-center)


def decompose(z, row, event, ref, guarded):
    case, phases, a = clock.cohort.arrays(z, row)
    t, leg = event["tick"], clock.cohort.LEGS.index(event["leg"])
    sl = slice(leg*3,leg*3+3)
    start = case["n"]
    entry = start + int(np.flatnonzero(a["write"][start:,1])[0])
    require(t-1-entry>=32 and event["age"]>12 and leg in (2,3)
            and phases[t] == phases[t-1] == "place_"+event["leg"]
            and np.all(a["write"][entry:t+1,1] == 1)
            and not np.any(phases[entry:t-event["age"]] == phases[t]),
            "outside the fully extended first swing")
    old = a["robust_targets"][:,26:38] if not guarded else z["cts_transfer_base"]
    trace = z["terminal_trace"]
    indices = trace[(trace[:,0]==t-1)|(trace[:,0]==t)]
    require(indices.shape == (2,39) and not indices[:,15:27].any()
            and np.array_equal(indices[:,27:],old[t-1:t+1]), "unexpected terminal feedback")
    target, stance = geometry(ref,a,entry,leg)
    bias = z["stand"][sl]-angles(ref["feet"][leg],leg)
    def current(k):
        frame, obs = a["rows"][k], a["robust_feedback"][k]
        measured = rotation(obs[3:6]).T @ (target-frame[1:4])
        delta = np.clip(measured-stance, -.05, .05)
        delta[2] = min(0.,delta[2])
        return delta
    fb = a["robust_feedback"]
    force = fb[t,12+leg]
    require(fb[t-1,12+leg] <= 5. < force, "not a delivered crossing")
    fraction = max(.8, float(np.clip((15.-force)/10.,0.,1.)))
    before = angles(stance+current(t-1),leg)+bias
    hold = angles(stance+current(t),leg)+bias
    final = angles(stance+fraction*current(t),leg)+bias
    err = float(np.max(np.abs(np.stack([before,final])-old[t-1:t+1,sl])))
    require(err < 1.e-6, (case["name"], t, "base target mismatch", err))
    # Keep previous guard and learned shifts fixed when decomposing the base.
    writes = a["write"][:,-12:]
    goals = np.tile(writes[t-1],(3,1))
    goals[1,sl] += hold-before
    goals[2,sl] += final-before
    up = rotation(fb[t,3:6])[2]
    heights = clock.height.feet(goals.reshape(3,4,3))[:,leg] @ up
    pose, release = np.diff(heights)*1000.
    require(abs(pose+release-event["parts_mm"]["base"]) < .001, "vertical closure")
    return dict(tick=t, age=event["age"], entry=entry, leg=event["leg"], force_N=float(force),
                after_N=event["after_N"], fraction=fraction, error_rad=err, geometry_mm=float(pose),
                release_mm=float(release), joint_mm=event["delta_mm"]["joint"],
                fixed_mm=event["parts_mm"]["transfer"], learned_mm=event["parts_mm"]["learned"])


def measure(base):
    field = base.parent/"go2-gen2-v2-field413"
    data = clock.pairs.read(base/"v2-clock1184/clock.json",LANDING)
    require(len(data["records"])==128 and data["public"] and not data["promote"], "changed scope")
    result = []
    for pair in data["records"]:
        role, seed = pair["role"], pair["seed"]
        for variant in ("original","transfer"):
            trial = pair[variant]
            events = [e for e in trial["contacts"] if e["age"]>12 and e["delta_mm"]["joint"]>5.]
            if not events:
                continue
            suffix = "10" if seed==226101 else "20"
            original = "103610" if seed==226101 else "113410"
            name = "v2-control"+(original if variant=="original" else "1175"+suffix)
            study = "m2" if variant=="original" else "transfer-m2"
            receipt, records = clock.pairs.verified(base,name,seed,study)
            row = records[role][trial["scene"]]
            require(data["receipts"][name]==receipt and row["evidence"]["hash"]==trial["hash"]
                    and pair["panel"]=="m2", "unmatched exposure")
            root = field/row["evidence"]["job"]
            clock.pairs.contents(root/"workbench/research/experiments/go2_compound_finish.py",BRAKE)
            home = root/"payload/runtime/docker/sim/app/elesim_sim/robot/go2/home_gait"
            clock.pairs.contents(home/"equations.py",IK)
            with np.load(BytesIO(clock.pairs.contents(home/"loaded_stand.npz",STAND)),allow_pickle=False) as ref:
                with clock.pairs.source(field,row) as z:
                    for event in events:
                        detail = decompose(z,row,event,ref,variant=="transfer")
                        result.append(dict(variant=variant,seed=seed,role=role,name=trial["name"],
                                           npz=trial["hash"],passed=trial["passed"],**detail))
    return dict(public=True,promote=False,landing=LANDING,brake=BRAKE,ik=IK,stand=STAND,events=result)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("out",type=Path)
    args = parser.parse_args()
    result = measure(args.root.resolve(strict=True))
    payload = json.dumps(result,sort_keys=True,allow_nan=False)
    with args.out.open("x") as out:
        out.write(payload)
    print(len(result["events"]),"verified events")
