"""Compare solved link meshes with the four-axis estimate on D100 replays."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from workbench.research.experiments.mobile_manipulation.d100_gains import GAINS, LINKS


def matrix(wxyz):
    return Rotation.from_quat(wxyz[..., [1,2,3,0]].reshape(-1,4)).as_matrix().reshape(*wxyz.shape[:-1],3,3)


def joint_mean(q):
    return np.concatenate((q[:,:,:2], q[:,:,2:12].reshape(*q.shape[:2],2,5).mean(3)), axis=2)


def report(root, name):
    with np.load(root/'input.npz') as source:
        commands = source['commands'].transpose(1,0,2)
        points = [r['point'] for r in json.loads(source['rows'].item())]
    verdicts = json.loads((root/(name+'.json')).read_text())
    with np.load(root/(name+'.npz')) as data:
        assert data['links'].tolist() == LINKS and data['points'].tolist() == points
        assert points == [r["point"] for r in verdicts] and len(points) == 68
        assert tuple(data["gains"]) == GAINS[name]
        pose, q = data['pose'], data['q']
        assert pose.shape == (2001,68,len(LINKS),7) and q.shape == (2001,68,14)
        assert np.max(abs(np.linalg.norm(pose[:,:,:,3:], axis=3)-1)) < 1e-4
        pair, force = data['pair_contact'], data['pair_force']
    measured = joint_mean(q)
    err = measured-commands
    rows = []
    for i, outcome in enumerate(verdicts):
        end = outcome["tick"]+1
        row = dict(point=points[i], reason=outcome["reason"], tick=end-1,
                   pair_ticks=int(pair[:end,i].sum()), max_force=float(force[:end,i].max()))
        for label, sl in (("pre",slice(0,end)), ("lift",slice(740,981))):
            delta = err[sl,i]
            bend = q[sl,i,2:12].reshape(-1,2,5)
            for j,key in enumerate(("linear_mm","roll_deg","b1_deg","b2_deg")):
                values = delta[:,j]*(1000 if j==0 else 180/np.pi)
                row[label+"_"+key+"_rmse"] = float(np.sqrt(np.mean(values**2)))
                row[label+"_"+key+"_peak"] = float(np.max(abs(values)))
                row[label+"_"+key+"_bias"] = float(values.mean())
            row[label+"_opposed"] = int(((delta[:,2] <= -.015) & (delta[:,3] >= .0075)).sum())
            row[label+"_bend_over"] = int((abs(delta[:,2:]) > .015).any(1).sum())
            row[label+"_spread_deg"] = float(np.rad2deg(np.ptp(bend,axis=2)).max())
            row[label+"_claw_mm"] = float(abs(q[sl,i,12:]).max()*1000)
            row[label+"_closure_mm"] = float((q[sl,i,13]-q[sl,i,12]).max()*1000)
        rows.append(row)
    save(root/(name+'-tracking.csv'), rows)
    print(name, Counter(r['reason'] for r in rows), 'first verdict', min(r['tick'] for r in rows),
          'contacts', sum(r["pair_ticks"] for r in rows), flush=True)
    return pose, q, commands, measured, rows


def save(path, rows):
    with path.open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def nearest(geo, claw, poses, limit):
    # AABB lower bounds prune only samples that cannot improve either minimum.
    mesh = geo.tri[claw].aabb_local
    fixed = geo.tri["housing"].aabb_local
    center = poses[:,:3,:3] @ ((mesh.min_+mesh.max_)/2) + poses[:,:3,3]
    reach = abs(poses[:,:3,:3]) @ ((mesh.max_-mesh.min_)/2)
    low = np.linalg.norm(np.maximum(0, np.maximum(fixed.min_-center-reach,
                                                 center-reach-fixed.max_)), axis=1)
    best = [(float("inf"), -1), (float("inf"), -1)]
    for tick in np.argsort(low[:max(limit,981)]):
        lower = low[tick]-1e-7
        if lower > max(b[0] for b in best):
            break
        windows = [tick < limit, 740 <= tick <= 980]
        if not any(valid and lower <= b[0] for b,valid in zip(best,windows)):
            continue
        d = geo.distance(poses[tick], claw)
        for i, valid in enumerate(windows):
            if valid and d < best[i][0]:
                best[i] = (d, int(tick))
    return best


def compare(root, name):
    from workbench.research.analysis.d100_clearance_causes import Geometry, CLAWS, transforms
    pose, q, commands, measured, rows = report(root, name)
    geo = Geometry()
    for i,row in enumerate(rows):
        end = row["tick"]+1
        frame = pose[:,i].astype(float)
        rot = matrix(frame[:,:,3:])
        inv = rot[:,0].transpose(0,2,1)
        for side, claw in zip(("L","R"), CLAWS):
            j = LINKS.index(claw)
            actual = np.zeros((len(q),4,4))
            actual[:,:3,:3] = inv @ rot[:,j]
            actual[:,:3,3] = (inv @ (frame[:,j,:3]-frame[:,0,:3])[:,:,None])[:,:,0]
            estimate = transforms(geo.arm, measured[:,i].astype(float), claw)
            estimate[:,:3,3] += estimate[:,:3,2]*q[:,i,12+(side=="R"),None]
            delta = np.linalg.norm(estimate[:,:3,3]-actual[:,:3,3],axis=1)*1000
            row[side+"_fk_lift_max_mm"] = float(delta[740:981].max())
            row[side+"_fk_home_mm"] = float(delta[0])
            for key, series in (("solved",actual),("mean",estimate)):
                for interval,(gap,tick) in zip(("pre","lift"),nearest(geo,claw,series,end)):
                    prefix = f"{side}_{key}_{interval}"
                    row[prefix+"_mm"] = gap*1000
                    row[prefix+"_tick"] = tick
        if i%10 == 0:
            print(name, i, row["R_solved_lift_mm"], row["R_fk_home_mm"], flush=True)
    save(root/(name+'-mesh.csv'),rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("names",nargs="+",choices=GAINS)
    parser.add_argument("--mesh",action="store_true")
    args = parser.parse_args()
    for key in args.names:
        (compare if args.mesh else report)(args.root,key)
