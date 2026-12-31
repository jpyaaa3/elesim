"""Offline geometry screen for D100. No robot, solver, or motion authorization."""
from __future__ import annotations

import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .go2_repair_pivot import write_csv
from ..experiments.go2_repair_pivot_control import SWEEP, choose_route, stretch_route, supported_step


def first_denied(xy,goal,yaw,center):
    """First denied proposal for the canonical, unreflected seven-step route."""
    p = xy.copy()
    for index,(leg,point) in enumerate(stretch_route(xy,goal,yaw),start=1):
        if supported_step(p,leg,point,center,np.zeros(3)) is None:
            return index
        p[leg] = point
    return None


def candidate_frames(xy,goal,origin):
    """Test common rigid motions within EntrySteps.fit_targets' existing limits."""
    delta = xy-goal
    for mode, raw in [('centroid',delta.mean(0)),('first',delta[0]),('first_yaw',delta[0])]:
        turn = 0.
        if mode=='first_yaw':
            arm = goal[0]-origin
            turn = .025*np.sign(arm[0]*raw[1]-arm[1]*raw[0])
        c,s = np.cos(turn),np.sin(turn)
        shift = raw*min(1.,.012/max(np.linalg.norm(raw),1.e-12))
        fitted = origin+shift+(goal-origin)@np.array([[c,s],[-s,c]])
        yield mode,fitted,shift,turn


def check(xy,goal,center,pose,ref,rotation):
    heading = pose[2]
    route = choose_route(xy,goal,heading,center,np.zeros(3))
    original = bool(route)
    denied = first_denied(xy,goal,heading,center) if not original else None
    strategy,shift,turn = 'original',np.zeros(2),0.
    if not original:
        for strategy,candidate,shift,turn in candidate_frames(xy,goal,pose[:2]):
            final = Rotation.from_euler('xyz', [*ref['stand_rpy'][:2],heading+turn])
            if (np.linalg.norm(np.r_[shift,ref['stand_body'][2]-ref['pos'][2]])>SWEEP
                    or (rotation.inv()*final).magnitude()>.05):
                continue
            route = choose_route(xy,candidate,heading+turn,center,np.zeros(3))
            if route:
                break
    return dict(original=original,canonical_denial=denied,proposal=bool(route),
                strategy=strategy if route else 'denied', candidate_mm=1000.*np.linalg.norm(shift) if route else None,
                candidate_rad=turn if route else None,
                min_margin_mm=1000.*min(p.margin for p in route) if route else None,
                route=' '.join(str(p.leg) for p in route))


def cases(ref,seed=1216660,samples=160):
    origin = ref['pos']
    heading = ref['rpy'][2]
    rotation = Rotation.from_euler('xyz',ref['rpy'])
    target = Rotation.from_euler('xyz',[*ref['stand_rpy'][:2],heading])
    goal = target.apply(ref['stand_feet_body'])[:,:2]+origin[:2]
    pose = np.r_[origin[:2],heading]
    base = ref['feet'][:,:2]
    cop = np.average(base,axis=0,weights=ref['loads'])
    for mm in (10,20,40):
        # Equal normalized draws across scales. No IK, support history,
        # stiffness, friction or joint state is inferred from these points.
        rng = np.random.default_rng(seed)
        j = mm*.001
        for index in range(samples):
            xy = base+rng.uniform(-j,j,size=(4,2))
            center = cop+rng.uniform(-.4*j,.4*j,size=2)
            result = check(xy,goal,center,pose,ref,rotation)
            yield dict(seed=seed,foot_mm=mm,cop_mm=mm*.4,index=index,**result,
                       feet_m=xy.tolist(),cop_m=center.tolist())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--snapshot',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    args = p.parse_args()
    with np.load(args.snapshot,allow_pickle=False) as z:
        rows = list(cases(dict(z)))
    summaries = []
    for size in sorted(set(r['foot_mm'] for r in rows)):
        subset = [r for r in rows if r['foot_mm']==size]
        result = dict(foot_mm=size,cop_mm=size*.4,synthetic=len(subset),
                      original=sum(r['original'] for r in subset),proposal=sum(r['proposal'] for r in subset),
                      canonical_first_denial=sum(r['canonical_denial']==1 for r in subset),
                      sha256=sha256(args.snapshot.read_bytes()).hexdigest())
        print(result)
        summaries.append(result)
    args.out.mkdir(exist_ok=True,parents=True)
    write_csv(args.out/'geometry_summary.csv',summaries)
    write_csv(args.out/'geometry_cases.csv',rows)


if __name__=='__main__':
    main()
