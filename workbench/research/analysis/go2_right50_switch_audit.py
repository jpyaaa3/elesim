"""Compare a brief rightward step with its signed target and check full-duration gait separately."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from go2_left_start_speed import summarize


def score(directory):
    episodes=json.loads((directory/'held-out.json').read_text())
    with np.load(directory/'replay.npz') as z:
        t=z['trace']
        half=t.shape[1]//2
        count=len(episodes)//2
        steady=[]
        for lane in np.flatnonzero((t[100:400,:,14]==-.05).all(axis=0)):
            m=summarize(t[100:551,lane,:13],z['foot_xy'][200:1100,lane],z['loads'][200:1100,lane],direction=-1)
            steady.append(dict(pose='home' if lane<half else 'capture',distance_mm=float(m['total_mm']),
                               cross_mm=float(m['cross_track_mm']),stop_mm=float(m['stop_mm']),
                               passed=bool(m['passed'] and abs(m['total_mm']-300)<=60 and m['cross_track_mm']<=60)))
        rows=[]
        for j,episode in enumerate(episodes):
            segment=episode['segments'][-1]
            if segment['command']!=[0.,-.05,0.]:
                continue
            lane=half-count+j%count+(j//count)*half
            start,end=segment['start'],segment['end']
            assert (t[start:end,lane,14]==-.05).all()
            w,x,y,zq=t[start,lane,3:7]
            h=np.arctan2(2*(w*zq+x*y),1-2*(y*y+zq*zq))
            displacement=t[start:end+1,lane,:2]-t[start,lane,:2]
            cross=float(np.max(abs(displacement@np.array([np.cos(h),np.sin(h)])))*1000)
            dist=-1000*segment['actual'][1]
            target=-1000*segment['target'][1]
            ratio=abs(dist-target)/target
            rows.append(dict(case=episode['case'],pose=episode['pose'],target_mm=target,
                             distance_mm=dist,cross_mm=cross,stop_mm=episode['stop_mm'],
                             relative_error=ratio,passed=bool(ratio<=.2 and cross<=.2*target)))
        tilt=np.rad2deg(np.arccos(np.clip(1-2*(t[:,:,4]**2+t[:,:,5]**2),-1,1)))
        falls=int(((tilt.max(axis=0)>=60)|(t[:,:,2].min(axis=0)<.15)).sum())
    return rows,steady,falls


def compare(previous, candidate):
    def rows(directory):
        with (directory/'short-steps.csv').open() as source:
            return {(r['case'],r['pose']):r for r in csv.DictReader(source)}

    before,after=rows(previous),rows(candidate)
    assert before.keys()==after.keys()
    with np.load(previous/'replay.npz') as baseline,np.load(candidate/'replay.npz') as trial:
        ref=baseline['trace']
        t=trial['trace']
        np.testing.assert_array_equal(ref[:,:,13:16],t[:,:,13:16])
        for field in ('route_names','routes'):
            np.testing.assert_array_equal(baseline[field],trial[field])
        affected=t[:,:,14]==-.05
        protected=~affected.any(axis=0)
        for key,factor in [('trace',1),('foot_xy',2),('loads',2)]:
            old,new=baseline[key],trial[key]
            np.testing.assert_array_equal(old[:,protected],new[:,protected])
            for lane in np.flatnonzero(~protected):
                end=int(np.flatnonzero(affected[:,lane])[0])*factor+int(key=='trace')
                np.testing.assert_array_equal(old[:end,lane],new[:end,lane])
    paired=[]
    for key,b in before.items():
        a=after[key]
        assert b['target_mm']==a['target_mm']
        row=dict(case=key[0],pose=key[1],target_mm=float(a['target_mm']))
        for label,r in [('previous',b),('candidate',a)]:
            for field in ('passed','distance_mm','cross_mm','stop_mm','relative_error'):
                row[f'{label}_{field}']=r[field]
        paired.append(row)
    with (candidate/'paired.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=paired[0])
        writer.writeheader()
        writer.writerows(paired)
    return dict(total_lanes=t.shape[1],protected_lanes=int(protected.sum()),
                recovered=sum(r['previous_passed']=='False' and r['candidate_passed']=='True' for r in paired),
                regressed=sum(r['previous_passed']=='True' and r['candidate_passed']=='False' for r in paired))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory',type=Path)
    parser.add_argument('--previous',type=Path)
    args=parser.parse_args()
    rows,steady,falls=score(args.directory)
    assert rows and len(steady)==2
    with (args.directory/'short-steps.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    summary=dict(step_passes=sum(r['passed'] for r in rows),steps=len(rows),steady=steady,falls=falls,
                 max_relative_error=max(r['relative_error'] for r in rows))
    if args.previous:
        summary['paired']=compare(args.previous,args.directory)
    (args.directory/'right50.json').write_text(json.dumps(summary,indent=2)+'\n')
