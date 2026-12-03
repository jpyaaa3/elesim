"""Verify a single stop-only change against its paired integrated replay."""
import argparse
import json
from pathlib import Path

import numpy as np


def audit(ref,trial,route,axis,speed,additional=()):
    old=ref['trace']
    t=trial['trace']
    n=t.shape[1]
    np.testing.assert_array_equal(ref['route_names'],trial['route_names'])
    np.testing.assert_array_equal(ref['routes'],trial['routes'])
    np.testing.assert_array_equal(old[:,:,13:16],t[:,:,13:16])
    cmd=t[:,:,13:16]
    stopped=np.all(cmd==0,axis=-1)
    names=trial['route_names'][trial['routes']]
    first=np.ones((len(t),n),dtype=bool)
    first[0]=False
    first[1:]=False
    for key,component,issued in [(route,axis,speed),*additional]:
        first[1:]|=(names[1:]==key)&stopped[1:]&(cmd[:-1,:,component]==issued)
    changes=[]
    protected=~first.any(axis=0)
    for key in ('trace','foot_xy','loads'):
        np.testing.assert_array_equal(ref[key][:,protected],trial[key][:,protected])
    for lane in np.flatnonzero(~protected):
        starts=np.flatnonzero(first[:,lane])
        onset=int(starts[0])
        for key,steps in [('trace',onset+1),('foot_xy',2*onset),('loads',2*onset)]:
            np.testing.assert_array_equal(ref[key][:steps,lane],trial[key][:steps,lane])
        for start in starts:
            key=names[start,lane]
            component=int(np.argmax(abs(cmd[start-1,lane])))
            issued=cmd[start-1,lane,component]
            subsequent=np.flatnonzero(~stopped[start:,lane])
            # Include the state at re-command before its first action takes effect.
            end=min(start+150,start+subsequent[0] if len(subsequent) else len(t)-1)
            def excursion(a):
                return float(1000*np.linalg.norm(a[start:end+1,lane,:2]-a[start,lane,:2],axis=1).max())
            moving_start=int(start)-1
            while moving_start>0 and cmd[moving_start-1,lane,component]==issued:
                moving_start-=1
            q=t[moving_start:start+1,lane,3:7]
            w,x,y,z=q.T
            h=np.unwrap(np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z)))
            changes.append(dict(lane=int(lane),pose='home' if lane<n//2 else 'capture',
                route=str(key),speed=float(issued),moving_ticks=int(start)-moving_start,stop_tick=int(start),hold_ticks=int(end-start),
                yaw_rad=float(h[-1]-h[0]),previous_mm=excursion(old),candidate_mm=excursion(t)))
    assert changes and np.isfinite(t).all()
    tilt=np.rad2deg(np.arccos(np.clip(1-2*(t[:,:,4]**2+t[:,:,5]**2),-1,1)))
    return dict(episodes=n,unchanged=int(protected.sum()),stops=changes,
                falls=int(((tilt.max(axis=0)>=60)|(t[:,:,2].min(axis=0)<.15)).sum()))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('previous',type=Path)
    parser.add_argument('candidate',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--route',required=True)
    parser.add_argument('--axis',required=True,type=int,choices=(0,1,2))
    parser.add_argument('--speed',required=True,type=float)
    parser.add_argument('--also',action='append',nargs=3,metavar=('ROUTE','AXIS','SPEED'),default=[])
    args=parser.parse_args()
    with np.load(args.previous) as ref,np.load(args.candidate) as trial:
        result=audit(ref,trial,args.route,args.axis,args.speed,[(k,int(a),float(v)) for k,a,v in args.also])
    args.output.write_text(json.dumps(result,indent=2)+'\n')
