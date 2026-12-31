"""When can the swing foot respond to a measured shortage in pair separation?"""
from argparse import ArgumentParser
from pathlib import Path
import json
import numpy as np

from .go2_robust_stand_geometry import LEGS,checked_path,read,require


def signals(phases,obs,clock,ref):
    """Strictly causal. Track only placements already accepted for two ticks."""
    done = []
    previous = None
    sent = False
    for k,p in enumerate(phases):
        if p=='walk':
            done.clear()
        if not p.startswith('place_') or not k or p!=phases[k-1]:
            previous=None
            sent=False
            continue
        i=LEGS.index(p[6:])
        if i not in done:
            done.append(i)
        now=obs[k]
        stamp=int(clock[k,1])
        if previous is not None and previous[0]==stamp:
            continue
        fresh=previous is not None and previous[1]<=5.
        previous=(stamp,now[12+i])
        if sent or not fresh or now[12+i]>5. or np.count_nonzero(now[12:16]>5.)<2:
            continue
        foot=now[40:].reshape(4,3)
        if foot[i,2]-np.median(np.delete(foot[:,2],i))<.003:
            continue
        candidates=[]
        for j in done:
            if i==j or now[12+j]<=5.:
                continue
            missing=np.linalg.norm(ref[i,:2]-ref[j,:2])-np.linalg.norm(foot[i]-foot[j])
            if missing>.02:
                candidates.append((float(missing*1000),j))
        if candidates:
            gap,j=max(candidates)
            sent=True
            yield dict(k=k,i=i,j=j,gap=gap,order=len(done),pair='-'.join(LEGS[b] for b in sorted((i,j))))


def assess(z,ref,n):
    events=[]
    for e in signals(z['robust_phase'],z['robust_feedback'],z['rl_clock'],ref):
        k,i,j=e['k'],e['i'],e['j']
        # Evaluation only. A delayed signal can arrive after first physical contact.
        phase=z['robust_phase']
        a=k
        while a and phase[a-1]==phase[k]:
            a-=1
        rows=z['rows']
        unloaded=np.flatnonzero(rows[a:k+1,10+i]<=5.)
        if not len(unloaded):
            continue
        start=a+int(unloaded[0])
        load=np.flatnonzero(rows[start:,10+i]>5.)
        if not len(load):
            continue
        t=start+int(load[0])
        feet=rows[t,44:56].reshape(4,3)
        gap=1000*(np.linalg.norm(ref[i,:2]-ref[j,:2])-np.linalg.norm(feet[i]-feet[j]))
        events.append(dict(e,age=k-n,margin=t-k,landing_gap=float(gap)))
    return events


def run(root,job):
    if job:
        folder=root/job
        reg=read(folder/'checks/training.json')
    else:
        folder=root
    output=[]
    for r in read(folder/'checks/stand-geometry.json'):
        source=folder if job else root/r['batch']
        file='results/'+r['name']+'.npz'
        sha=reg['files'][job+'/'+file] if job else r['sha']
        with np.load(checked_path(source,file,sha)) as z, np.load(source/'src/home_gait/loaded_stand.npz') as s:
            c=json.loads(str(z['case']))
            require(c['name']==r['name'] and c['split']==('train' if job else 'development'),'bad source')
            events=assess(z,s['feet'],c['n'])
        g=r.get('geometry')
        output.append(dict(name=r['name'],events=events,passed=r['passed'],reason=r['reason'],
                           limiting=g['pair'] if g else None,issues=r.get('issues',{})))
    (folder/'checks/span-flight.json').write_text(json.dumps(output,indent=1,allow_nan=False)+'\n')
    return output


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    root=parser.parse_args().root
    for rows in [run(root,None),sum([run(root,f'zq{i:02d}') for i in range(1,5)],[])]:
        events=[e for r in rows for e in r['events']]
        print(len(rows),len(events),sum(e['margin']>=3 for e in events),sum(e['landing_gap']>20 for e in events))
        for r in rows:
            if 'footprint_mm' in r['issues']:
                print(r['name'],r['limiting'],[(e['pair'],e['margin'],round(e['landing_gap'])) for e in r['events']])
