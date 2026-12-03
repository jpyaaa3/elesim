"""Pair intermediate-speed stop distances while checking unchanged commanded motion."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np


def compare(previous, candidate):
    groups=defaultdict(list)
    for name in ('forward','back','left','right'):
        for ticks in (243,300):
            stem=f'{name}-{ticks}'
            with (previous/(stem+'.csv')).open() as f, (candidate/(stem+'.csv')).open() as g:
                prior=list(csv.DictReader(f))
                trial=list(csv.DictReader(g))
            with np.load(previous/(stem+'.npz')) as a,np.load(candidate/(stem+'.npz')) as b:
                assert len(prior)==len(trial)==len(b['cases'])==32
                for k in ('headings','cases'):
                    np.testing.assert_array_equal(a[k],b[k])
                for k,stop in [('state',ticks+1),('loads',2*ticks),('feet',2*ticks)]:
                    np.testing.assert_array_equal(a[k][:stop],b[k][:stop])
                state=b['state']
                assert np.isfinite(state).all()
                falls=(state[:,:,2].min(0)<.15)|((1.-2.*(state[:,:,4:6]**2).sum(2)).min(0)<=.5)
            for lane,(a,b) in enumerate(zip(prior,trial)):
                for k in ('primitive','pose','speed','yaw','motion','total_mm','late_mm_s','cross_track_mm','alternating'):
                    assert a[k]==b[k],(stem,lane,k)
                assert float(a['stop_mm'])==float(b['previous_stop_mm'])
                groups[name,float(b['speed'])].append((a,b,falls[lane]))
    result=[]
    for (name,speed),rows in groups.items():
        assert len({(r['pose'],r['yaw'],r['motion']) for _,r,_ in rows})==len(rows)==16
        before=np.array([float(a['stop_mm']) for a,_,_ in rows])
        after=np.array([float(b['stop_mm']) for _,b,_ in rows])
        result.append(dict(primitive=name,speed_m_s=speed,cases=len(rows),
                           movement_before=sum(a['qualified']=='True' for a,_,_ in rows),
                           movement_after=sum(b['qualified']=='True' for _,b,_ in rows),
                           improved=int((after<before).sum()),falls=sum(int(f) for _,_,f in rows),
                           old_median_mm=float(np.median(before)),new_median_mm=float(np.median(after)),
                           old_max_mm=float(before.max()),new_max_mm=float(after.max()),
                           worst_paired_increase_mm=float((after-before).max())))
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for arg in ('previous','candidate','output'):
        parser.add_argument(arg,type=Path)
    args=parser.parse_args()
    rows=compare(args.previous,args.candidate)
    with args.output.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
