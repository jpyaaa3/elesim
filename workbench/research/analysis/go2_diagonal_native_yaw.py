"""Compare yaw drift during Stand release with the yaw of the four planted pads."""
import argparse
import csv
from pathlib import Path

import numpy as np


def compare(source,stand):
    with np.load(stand) as profile:
        nominal=profile['feet'][:,:2]
    neutral=.5*(nominal+nominal[[1,0,3,2]]*[1.,-1.])
    neutral-=neutral.mean(0)
    with (source/'braking.csv').open() as f:rows=list(csv.DictReader(f))
    out=[]
    with np.load(source/'braking.npz') as z:
        for i,row in enumerate(rows):
            aligned=np.flatnonzero(z['age'][:,i]==0).item()+np.arange(221)
            np.testing.assert_array_equal(z['age'][aligned,i],np.arange(221))
            y=np.unwrap(z['rpy'][aligned,i,2])
            pads=z['feet'][aligned,i,:,:2]
            centered=pads-pads.mean(axis=1,keepdims=True)
            sin=(neutral[:,0]*centered[:,:,1]-neutral[:,1]*centered[:,:,0]).sum(1)
            cos=(neutral*centered).sum((1,2))
            delta=np.rad2deg(np.unwrap(np.arctan2(sin,cos)-y))
            cycles=np.rad2deg(np.diff(y[::48]))
            worst=abs(cycles).argmax()
            np.testing.assert_allclose(abs(cycles[worst]),float(row['max_cycle_net_deg']),atol=1.e-8)
            out.append(dict(**{k:row[k] for k in ('wait','heading','vx','vy')},
                       both_at_096_144=bool((z['load'][aligned[96:145],i,:]>1.).all()),
                       footprint_minus_body_096_deg=delta[96],native_096_144_deg=cycles[2],
                       native_096_220_deg=np.rad2deg(y[220]-y[96]),
                       worst_cycle_start_ms=480*worst,worst_cycle_deg=cycles[worst]))
    with (source/'native-yaw.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,out[0]);writer.writeheader();writer.writerows(out)
    return out


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path);p.add_argument('stand',type=Path)
    a=p.parse_args();compare(a.source,a.stand)
