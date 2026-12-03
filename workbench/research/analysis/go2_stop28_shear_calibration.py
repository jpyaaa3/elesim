"""Estimate commanded shear/load ceilings from independent baseline stance segments."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory',type=Path)
    folder=parser.parse_args().directory
    with np.load(folder/'ramp-0.npz') as d:
        f=d['feet'][:85,:,:,:2]
        n=d['loads'][:85]
        r=np.linalg.norm(d['reaction_xy'][:85],axis=-1)
    rows=[]
    for lane in range(n.shape[1]):
        for leg in range(4):
            contact=n[:,lane,leg]>1.
            bounds=np.flatnonzero(np.diff(np.r_[False,contact,False]))
            for start,end in zip(bounds[::2],bounds[1::2]):
                z=n[start:end,lane,leg]
                substantial=z>8.
                if not substantial.any():
                    continue
                foot=f[start:end,lane,leg]
                travel=np.linalg.norm(foot-foot[0],axis=1).max()
                ratio=(r[start:end,lane,leg][substantial]/z[substantial]).max()
                rows.append(dict(lane=lane,leg=leg,start=start,end=end,peak_ratio=ratio,travel_m=travel))
    with (folder/'stance.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    caps=[]
    for legs in ((0,1),(2,3)):
        groups=[[x['peak_ratio'] for x in rows if x['leg'] in legs and (x['travel_m']<=.01)==stable]
                for stable in (True,False)]
        # Use a high quantile from successful contacts; do not interpret this
        # descriptive ratio as an identified Coulomb coefficient.
        caps.extend([float(np.quantile(groups[0],.90))]*2)
        print(legs,[(len(g),np.quantile(g,[.5,.9]).tolist()) if g else (0,[]) for g in groups])
    (folder/'caps.json').write_text(json.dumps(caps)+'\n')
    print(caps)


if __name__=='__main__':
    main()
