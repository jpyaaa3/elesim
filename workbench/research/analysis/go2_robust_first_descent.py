"""How much warning does delivered first-foot descent give before true loading?"""
import argparse
import json
from pathlib import Path
import numpy as np
from .go2_robust_receive_pulse import checked_path, read, require, REVIEW, trigger

PARENTS=('xe01','xf01','xf02','xf03','xe05','xe06','xe07','xe08')
TOES=('place_FL','place_FR','place_RL','place_RR')


def detect(phase, obs, stamps, n):
    # No undelayed contact, score, case ID or future toe identity is available.
    toe = None
    prev = None
    for k in range(n+1, len(phase)):
        if phase[k] not in TOES:
            if toe is not None:
                break
            continue
        leg = TOES.index(phase[k])
        if toe is not None and leg != toe:
            break
        if toe is None and phase[k-1] != phase[k]:
            continue
        toe = leg
        z = obs[k,42+3*leg]
        stamp = int(stamps[k])
        if prev is not None:
            when, height = prev
            if stamp == when:
                continue
            require(stamp>when, 'regressed joint clock')
            speed = 100*(height-z)/(stamp-when)
            if speed>0 and z<=.045 and obs[k,12+leg]<=5.:
                return k, leg, float(speed)
        prev = stamp,z
    return None


def measure(z,n):
    phase,obs,stamps,truth=z['robust_phase'],z['robust_feedback'],z['rl_clock'][:,0],z['rows']
    np.testing.assert_array_equal(obs[:,40:52],truth[stamps,44:56])
    event=detect(phase,obs,stamps,n)
    row=dict(warning=None)
    if event:
        k,leg,speed=event
        start=k
        while start>n and phase[start-1]==phase[k]:
            start-=1
        force=truth[:,10+leg]
        flight=np.flatnonzero(force[start:k+1]<=5.)
        if flight.size:
            launch=start+int(flight[0])
            landed=np.flatnonzero(force[launch:]>5.)
            if landed.size:
                t=launch+int(landed[0])
                row.update(warning=t-k,observed=k-n,leg=leg,speed=speed,
                           peak_n=float(force[t:t+4].max()))
    return row


def scan(root):
    rows=[]
    for r in read(checked_path(root,'checks/lift-audit.json',REVIEW)):
        if r['branch'] != 'before':
            continue
        job=PARENTS[int(r['job'][-1])-1]
        path=checked_path(root/job,'results/'+r['name']+'.npz',r['sha'])
        with np.load(path,allow_pickle=False) as z:
            n=json.loads(str(z['case']))['n']
            row=dict(job=job,name=r['name'],passed=r['passed'],veto=trigger(r),**measure(z,n))
            rows.append(row)
    require(len(rows)==80,'incomplete audit')
    return rows


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    args=parser.parse_args()
    print(json.dumps(scan(args.root),indent=2,allow_nan=False))
