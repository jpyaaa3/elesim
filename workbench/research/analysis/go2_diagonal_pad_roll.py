"""Resolve the scored pad-center displacement into rolling and residual travel on a flat plane."""
import argparse
import csv
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation


def first_crossing(q, rpy, feet, loads, radius):
    n=len(q)
    base=Rotation.from_euler('xyz',np.repeat(rpy,4,axis=0))
    hip,thigh,calf=q.reshape(n,3,4).transpose(1,0,2)
    attitude=(base*Rotation.from_euler('x',hip.ravel())*
              Rotation.from_euler('y',(thigh+calf).ravel())).as_quat().reshape(n,4,4)
    first=Rotation.from_quat(attitude[:-1].reshape(-1,4))
    last=Rotation.from_quat(attitude[1:].reshape(-1,4))
    angle=(last*first.inv()).as_rotvec().reshape(n-1,4,3)
    # v_center = omega cross (+radius * normal) for a sphere rolling on a plane.
    roll_step=radius*angle[:,:,[1,0]]*[1.,-1.]
    contact=loads>1.
    anchor=feet[0,:,:2].copy()
    rolling=np.zeros((4,2))
    onset=np.zeros(4,int)
    for t in range(1,n):
        reset=~(contact[t-1]&contact[t])
        anchor[reset]=feet[t,reset,:2]
        onset[reset]=t
        rolling+=roll_step[t-1]
        rolling[reset]=0
        observed=feet[t,:,:2]-anchor
        travel=np.linalg.norm(observed,axis=1)*contact[t]
        leg=travel.argmax()
        if travel[leg]>.01:
            direction=observed[leg]/travel[leg]
            return dict(tick=t,leg=['FL','FR','RL','RR'][leg],anchor_tick=onset[leg],
                        center_mm=1000*travel[leg],rolling_along_mm=1000*(rolling[leg]@direction),
                        residual_mm=1000*np.linalg.norm(observed[leg]-rolling[leg]))
    return dict(tick=None,leg=None,anchor_tick=None,center_mm=None,rolling_along_mm=None,residual_mm=None)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('urdf',type=Path)
    p.add_argument('trace',type=Path)
    p.add_argument('output',type=Path)
    args=p.parse_args()
    model=ET.parse(args.urdf)
    legs=('FL','FR','RL','RR')
    radii=[float(model.find(f"link[@name='{leg}_foot']/collision/geometry/sphere").attrib['radius']) for leg in legs]
    if len(set(radii))!=1:
        raise ValueError('Expected four identical spherical pads')
    with np.load(args.trace) as log:
        age,q,rpy,feet,load=(log[k] for k in ('age','q','rpy','feet','load'))
        rows=[]
        for i in range(age.shape[1]):
            keep=(age[:,i]>=0)&(age[:,i]<=220)
            rows.append(dict(lane=i,**first_crossing(q[keep,i],rpy[keep,i],feet[keep,i],load[keep,i],radii[0])))
    with args.output.open('w') as stream:
        out=csv.DictWriter(stream,rows[0]);out.writeheader();out.writerows(rows)


if __name__=='__main__':
    main()
