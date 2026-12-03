"""Score the shared one-second hold of planted PPO and archived MPC, then audit the full PPO hold."""
import argparse
import csv
from pathlib import Path

import numpy as np
from go2_reward_audit import k, planted_score, trim_interval_score, trim_quality, yaw


def compare(path, refs):
    with np.load(path) as data:
        state, feet, loads, origin, target, cases = (data[key] for key in
            ('state','feet','loads','anchor','target','cases'))
    rows = []
    commands = {(.01,0.):0, (-.025,0.):1, (0.,.025):5, (0.,-.025):6}
    for lane,(mode,dx,dy) in enumerate(cases):
        assert mode == 3 and (dx,dy) in commands
        pose = 'home' if lane < len(cases)//2 else 'capture'
        case = commands[dx,dy]
        ref = refs[pose,case]
        ramp = 20 if dx>0 else 50
        end = ramp+50
        goal_xy = target[lane]-state[0,lane,:2]
        scale = np.minimum(np.arange(1,len(state))/ramp,1.)
        dist = np.linalg.norm(goal_xy)
        assert abs(1000*dist-float(ref['target_mm'])) < .001
        err = np.linalg.norm(state[1:,lane,:2]-state[0,lane,:2]-scale[:,None]*goal_xy,axis=1)
        slip = np.linalg.norm(feet[:,lane]-origin[lane],axis=2).max(axis=1)
        foot = slip.reshape(-1,2).max(axis=1)
        contact = np.all(loads[:,lane]>1.,axis=1)
        touched = contact.reshape(-1,2).all(axis=1)
        intact = np.logical_and.accumulate(touched)
        heading = yaw(state[:,lane,3:7])
        body = 6*k(err,.008)+k(heading[1:]-heading[0],np.deg2rad(3))
        def score(excursion,interval):
            quality = trim_quality(planted_score(body,excursion,touched),err,dist,ramp)
            return trim_interval_score(quality,intact,interval)
        hold = slice(ramp,end)
        lost = np.flatnonzero(~contact)
        rows.append(dict(candidate=path.stem,pose=pose,case=case,dx_mm=1000*dx,dy_mm=1000*dy,
                         hold_reward=score(foot,hold),mpc_hold_reward=float(ref['actual_v3']),
                         frozen_hold_reward=float(ref['frozen_v3']),
                         matched_drag_hold_reward=score(np.maximum(foot,dist*scale),hold),
                         hold_endpoint_mm=1000*err[end-1],mpc_hold_endpoint_mm=float(ref['endpoint_error_mm']),
                         hold_foot_mm=1000*foot[hold].max(),mpc_hold_foot_mm=float(ref['max_foot_mm']),
                         full_hold_reward=score(foot,slice(ramp,None)),final_error_mm=1000*err[-1],
                         full_foot_mm=1000*slip.max(),lost_100hz_ticks=len(lost),
                         first_lost_s=.01*(lost[0]+1) if len(lost) else ''))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('reference',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('candidates',type=Path,nargs='+')
    args = parser.parse_args()
    with args.reference.open() as f:
        refs = {(r['pose'],int(r['case'])):r for r in csv.DictReader(f) if r['phase']=='hold'}
    rows = [r for path in args.candidates for r in compare(path,refs)]
    with args.output.open('w',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__=='__main__':
    main()
