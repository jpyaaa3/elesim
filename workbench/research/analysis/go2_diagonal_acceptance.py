"""Compare the four-direction brake with both accepted distance references."""
import argparse
import csv
from pathlib import Path
import numpy as np


def rows(path):
    with (path/'braking.csv').open() as stream:
        return list(csv.DictReader(stream))


def compare(candidate, reference, original, *, slip_mm=10.):
    if not np.isfinite(slip_mm) or slip_mm <= 0:
        raise ValueError("Expected a positive finite planar slip limit in mm")
    old, primary, tested=rows(original),rows(reference),rows(candidate)
    if len(tested)!=32 or len(primary)!=32 or len(old)!=32:
        raise ValueError('Expected eight starts and four directions')
    with np.load(reference/'trace.npz') as a,np.load(candidate/'trace.npz') as b:
        before=a['data'][:,:,0]<300
        np.testing.assert_array_equal(a['data'][before],b['data'][before])
    with np.load(reference/'braking.npz') as a,np.load(candidate/'braking.npz') as b:
        for key in ('feet','load','pos','rpy','q','vel'):
            np.testing.assert_array_equal(a[key][a['age']==0],b[key][b['age']==0])
    seen=set()
    paired=[]
    for row,base,cur in zip(old,primary,tested,strict=True):
        key=tuple(cur[k] for k in ('wait','heading','vx','vy'))
        if key in seen or any(tuple(other[k] for k in ('wait','heading','vx','vy'))!=key for other in (row,base)):
            raise ValueError(f'Mismatched cases at {key}')
        seen.add(key)
        distance=all(float(cur[k])<=min(float(row[k]),float(base[k]))
                     for k in ('final_distance_cm','peak_distance_cm'))
        slip=float(cur['slip_mm'])<=slip_mm
        yaw=float(cur['max_cycle_net_deg'])<=.25
        stand=bool(int(cur['stand_ok']))
        paired.append(dict(**cur,distance_pass=int(distance),slip_pass=int(slip),yaw_pass=int(yaw),
                           all_pass=int(distance and slip and yaw and stand)))
    name = 'acceptance.csv' if slip_mm == 10. else f'acceptance-{slip_mm:g}mm.csv'
    with (candidate/name).open('w') as stream:
        w=csv.DictWriter(stream,paired[0]);w.writeheader();w.writerows(paired)
    for vx,vy in ((.8,.35),(.8,-.35),(-.8,.35),(-.8,-.35)):
        group=[r for r in paired if (float(r['vx']),float(r['vy']))==(vx,vy)]
        assert len(group)==8
        print(vx,vy,*[sum(int(r[k]) for r in group) for k in ('all_pass','distance_pass','stand_ok','slip_pass','yaw_pass')],
              *[round(max(float(r[k]) for r in group),3) for k in ('slip_mm','max_cycle_net_deg')])
    return sum(r['all_pass'] for r in paired)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('candidate','reference','original'):p.add_argument(k,type=Path)
    p.add_argument('--slip-mm',type=float,default=10.,help='Maximum horizontal travel of a pad during continuous contact, in mm')
    a=p.parse_args()
    print('all',compare(a.candidate,a.reference,a.original,slip_mm=a.slip_mm),'/ 32')
