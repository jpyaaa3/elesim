"""Audit the selected fixed-speed routes against their immediately preceding integrated replay."""
import argparse
import json
from pathlib import Path

import numpy as np

from go2_left_start_speed import summarize


def audit(previous, candidate, *, lateral_crawl=False, back_crawl=False):
    trace=candidate['trace']
    n=trace.shape[1]//2
    assert trace.shape==(650,2*n,28) and np.isfinite(trace).all()
    commands=trace[:,:,13:16]
    np.testing.assert_array_equal(commands,previous['trace'][:,:,13:16])
    np.testing.assert_array_equal(candidate['route_names'][:len(previous['route_names'])],previous['route_names'])
    names=candidate['route_names'][candidate['routes']]
    pair=('left-crawl','right-crawl') if lateral_crawl else ('forward-low','back-low')
    axis=1 if lateral_crawl else 0
    speed=.025 if lateral_crawl or back_crawl else .08
    directions=(1,-1)
    if back_crawl:
        pair=('back-crawl',)
        directions=(-1,)
    active=np.isin(names,pair)
    moving=np.any(commands!=0,axis=2)
    expected=(abs(commands[:,:,axis])==speed)&(commands[:,:,1-axis]==0)&(commands[:,:,2]==0)
    if back_crawl:
        expected &= commands[:,:,axis]<0
    np.testing.assert_array_equal(active & moving,expected)
    for label,sign in zip(pair,directions):
        np.testing.assert_array_equal((names==label)&moving,expected&(sign*commands[:,:,axis]>0))
    protected=~active.any(axis=0)
    for key in ('trace','foot_xy','loads','routes'):
        np.testing.assert_array_equal(candidate[key][:,protected],previous[key][:,protected])
    rows=[]
    for i in np.flatnonzero(expected[100:400].all(axis=0)):
        sign=np.sign(commands[100,i,axis])
        target=speed*6000
        stats={}
        for label,data in [('previous',previous),('candidate',candidate)]:
            m=summarize(data['trace'][100:551,i,:13],data['foot_xy'][200:1100,i],
                        data['loads'][200:1100,i],direction=sign,mode=axis)
            stats[label]=dict(total_mm=float(m['total_mm']),stop_mm=float(m['stop_mm']),
                              cross_mm=float(m['cross_track_mm']),late_mm_s=float(m['late_mm_s']),
                              landings=[m[k] for k in ('FL','FR','RL','RR')],
                              passed=bool(m['passed'] and abs(m['total_mm']-target)<=.2*target
                                          and m['cross_track_mm']<=.2*target
                                          and (speed!=.025 or abs(m['late_mm_s']-25)<=5)))
        rows.append(dict(pose='home' if i<n else 'capture',speed_m_s=float(speed*sign),**stats))
    assert len(rows)==2*len(directions)
    tilt=np.rad2deg(np.arccos(np.clip(1-2*(trace[:,:,4]**2+trace[:,:,5]**2),-1,1)))
    return dict(episodes=2*n,unchanged=int(protected.sum()),new_route=int((~protected).sum()),
                falls=int(((tilt.max(axis=0)>=60)|(trace[:,:,2].min(axis=0)<.15)).sum()),steady=rows)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('previous',type=Path)
    parser.add_argument('candidate',type=Path)
    parser.add_argument('output',type=Path)
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument('--lateral-crawl',action='store_true')
    mode.add_argument('--back-crawl',action='store_true')
    args=parser.parse_args()
    with np.load(args.previous) as prev,np.load(args.candidate) as new:
        result=audit(prev,new,lateral_crawl=args.lateral_crawl,back_crawl=args.back_crawl)
    args.output.write_text(json.dumps(result,indent=2)+'\n')
