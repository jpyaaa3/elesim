"""Check matched development brakes without reusing short training scores as tests."""
import argparse
import json
from pathlib import Path

import numpy as np

from .go2_compound_audit import check_force, fingerprint
from .go2_compound_score import score, velocity
from .go2_compound_transitions import write_table


def outcome(f):
    d = score(f)
    with np.load(f,allow_pickle=False) as z:
        c=json.loads(str(z['case']))
        check_force(z,c,d)
        n=c.get('n',350)
        k=d['ticks']
        end=n+220
        r=z['rows']
        if not d['independent'] or k<=n:
            raise ValueError('Missing physical brake')
        first=np.flatnonzero(abs(r[:,4:6]).max(axis=1)>10.)
        pitch_peak=n+abs(r[n:,5]).argmax()
        roll_peak=n+abs(r[n:,4]).argmax()
        v=velocity(r)
        stages=z['stages']
        steps=[(j-n,str(stages[j])) for j in range(n+1,k)
               if stages[j]!=stages[j-1] and stages[j].startswith('place')]
        run=next((j-n for j in range(n+1,k+1) if r[j:,9].all()),None)
        entry=int(z['entry'])
        offset=int(z.get('release_offset',0))
        upright=(k==end and not d['fault'] and not d['recovery'] and not d['reposition']
                 and not len(first) and d['home'] and d['stand'])
        return dict(name=f.stem,key=c['key'],release=n,ticks=k,pre_vx=float(v[n-10:n,0].mean()),
                    roll=d['roll'],pitch=d['pitch'],release_roll_deg=r[roll_peak,4],
                    release_pitch_deg=r[pitch_peak,5],peak_roll_at=roll_peak-n,peak_pitch_at=pitch_peak-n,
                    first_tilt=int(first[0]) if len(first) else None,
                    max_front_n=r[n:,10:12].max(),front_at_roll_n=r[roll_peak,10:12].max(),
                    standby=run,offset=offset,delay=entry-n-24 if entry>=0 else None,steps=steps,
                    final100=d['home'],stable50=d['stand'],upright=bool(upright),
                    fault=d['fault'],stop_cm=d['peak_cm'],sha256=fingerprint(f)),r


def cohorts(root,suite):
    path=root/'results'
    mass=suite=='massRelease'
    folder=path/suite if mass else path
    cases=json.loads((root/'plans'/(suite+'.json')).read_text())
    for c in cases:
        name=c['name']
        if suite in ('settle','level'):
            control=path/(name.removeprefix(suite+'-')+'.npz')
        elif suite=='sweep':
            if not name.endswith('bearing'):
                continue
            control=path/(name.removesuffix('bearing')+'original.npz')
        elif suite in ('launch','confirm'):
            control=path/(name.removeprefix(suite+'-')+'.npz')
        elif 'correction' in c:
            seed=c['correction']['seed']
            control=path/(f'train2-{seed}-plain-1.npz' if mass else f'train1-{seed}-plain-4.npz')
        elif mass:
            control=folder/'mass-release-fixed-0.npz'
        else:
            control=folder/(name.rsplit('-',1)[0]+'-0.npz')
        yield control,folder/(name+'.npz')


def report(root,suite):
    rows={}
    for control,current in cohorts(root,suite):
        b,r0=outcome(control)
        d,r=outcome(current)
        n=d['release']
        if n!=b['release']:
            raise ValueError('Unmatched release')
        # The policies are identical until the first possible handoff.
        start=n+24
        if suite in ('launch','confirm','sweep','settle','level'):
            with np.load(current,allow_pickle=False) as trial:
                commands=json.loads(str(trial['case'])).get('switch',[])
            start=min([n]+[i for i,u in commands if not np.any(u)])
        if suite in ('settle','level'):
            start+=24
        np.testing.assert_array_equal(r0[:start+1],r[:start+1])
        for record in (b,d):
            record['reference']=b['name']
            rows[record['name']]=record
    write_table(root/'checks'/(suite+'.csv'),list(rows.values()))
    for x in rows.values():
        print(x['name'], 'hold',x['standby'],'shift',x['offset'],'delay',x['delay'],'peak',round(x['roll'],3),
              round(x['pitch'],3),'tilt',x['first_tilt'],'stable',x['upright'],x['fault'])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('suite',choices=['massRelease','restart','launch','confirm','sweep','settle','level'])
    report(**vars(p.parse_args()))
