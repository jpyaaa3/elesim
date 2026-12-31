"""Compare measured footprint rotation and complete unloaded swings during the turn."""
import argparse
import csv
from pathlib import Path

import numpy as np


def intervals(mask):
    edges=np.diff(np.r_[False,mask,False].astype(int))
    return zip(np.flatnonzero(edges==1),np.flatnonzero(edges==-1))


def measure(folder):
    with (folder/'comparison.csv').open() as stream:
        rows=list(csv.DictReader(stream))
    with np.load(folder/'motion.npz') as m:
        n=round(float(m['duration'])/float(m['dt']))
        links=m['links'].tolist()
        idx=[links.index(f'{leg}_foot') for leg in ('FL','FR','RL','RR')]
        for lane,row in enumerate(rows):
            foot=m['pos'][:n//2+1,lane][:,idx,:2]
            centered=foot-foot.mean(axis=1,keepdims=True)
            x,y=centered[0].T
            angle=np.unwrap(np.arctan2((x*centered[:,:,1]-y*centered[:,:,0]).sum(1),
                                       (centered*centered[0]).sum((1,2))))
            twist=m['angle_rad'][:n+1:2,lane]-angle
            xy=m['foot_world'][:n+1,lane,:,:2]
            airborne=m['load'][:n+1,lane]<=1
            strides=[]
            for leg in range(4):
                for start,end in intervals(airborne[:,leg]):
                    if start>0 and end<=n:
                        strides.append(np.linalg.norm(xy[end,leg]-xy[start-1,leg]))
            releases=[]
            for pair,other in [([0,3],[1,2]),([1,2],[0,3])]:
                diagonal=airborne[:,pair].all(1)&~airborne[:,other].any(1)
                releases.extend((start,pair[0]) for start,end in intervals(diagonal) if end-start>=2)
            seq=[pair for _,pair in sorted(releases)]
            row.update(twist_deg=np.rad2deg(abs(twist).max()),full_swing_cm=100*max(strides,default=0),
                       burst_cm=100*np.linalg.norm(foot[5:]-foot[:-5],axis=2).max(),
                       alternating_events=int(bool(seq))+sum(a!=b for a,b in zip(seq,seq[1:])))
    return rows


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('before',type=Path);p.add_argument('after',type=Path);p.add_argument('output',type=Path)
    p.add_argument('--labels',nargs=2,default=('original','short'))
    args=p.parse_args()
    rows=[dict(controller=label,**row) for label,folder in zip(args.labels,(args.before,args.after)) for row in measure(folder)]
    with args.output.open('w',newline='') as stream:
        fields=dict.fromkeys(key for row in rows for key in row)
        w=csv.DictWriter(stream,fields);w.writeheader();w.writerows(rows)
