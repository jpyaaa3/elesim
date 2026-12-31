"""Trace paired walking decisions into subsequent braking on disclosed training."""
from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path
import json

import numpy as np

from ..experiments.go2_robust_context import matched, target_name
from .go2_robust_acceptance_registry import checked_path, fingerprint, read, require
from .go2_robust_acceptance_contribution import contrast
from .go2_robust_acceptance_trials import rescore
from .go2_robust_ramp_pairs import motion_rear_gap
from .go2_robust_return_split import split_pair
from .go2_robust_turn_warning import second_step, JOBS


def readout(z, n):
    rows = z['rows']
    require(len(rows) >= n+32 and not rows[n:,56:59].any(), 'missing release window')
    r = rows[n:n+32]
    decision = second_step(z,n)
    options = z['rl_options']
    brake = options[options[:,1]==3]
    require(len(brake)<=1 and (not len(brake) or brake[0,0]>=n), 'ambiguous brake')
    return dict(release_n=r[0,10:14].tolist(),rear_impulse_ns=(.01*r[1:25,12:14].sum(0)).tolist(),
                rear_gap_ms=int(motion_rear_gap(r))*10,peak_pitch=float(abs(r[:,5]).max()),
                brake=int(brake[0,2]) if len(brake) else None,
                moved=decision['second'] if decision else None, fault=str(z['fault']))


def pair(items, stand):
    require(len(items)==2 and matched([(c,d) for c,d,_ in items])[1]==['',''], 'invalid action pair')
    items.sort(key=lambda t:t[1]['options'][int(t[1]['experiment'][0]),2])
    (c,x,p),(d,y,q)=items
    n=c['n']
    gains=split_pair(x,y,n)
    with np.load(p,allow_pickle=False) as a,np.load(q,allow_pickle=False) as b:
        effect=contrast(dict(a),dict(b),role='training')
        t=effect['first_write']
        require(effect['next_tick'] and gains['tick']<=t<n and effect['load_changed'],'unconfirmed effect')
        off,on=readout(a,n),readout(b,n)
        loads=a['rows'][:,10:14]
        k=effect['first_load_response']
        change=b['rows'][k,10:14]-loads[k]
        for side, data in ((off,a),(on,b)):
            side['name']=json.loads(str(data['case']))['name']
    for side,path,condition in ((off,p,c),(on,q,d)):
        motion=rescore(path,condition,stand,'training')
        side.update(passed=motion['status']=='PASS',reason=motion['reason'],sha256=fingerprint(path))
    return dict(key=c['key'],noise=c['robust']['noise'],channel=target_name(c['robust']),
                release=n,first_write=t,first_load=k,load_change_n=change.tolist(),
                off=off,on=on,**gains)


def run(folder):
    job=folder.name
    require(job in JOBS,'training only')
    report=read(folder/'checks/training.json')
    def path(name):
        return checked_path(folder,name,report['files'][job+'/'+name])
    with np.load(path('src/home_gait/loaded_stand.npz'),allow_pickle=False) as z:
        stand=dict(z)
    plan={c['name']:c for c in read(path('plans/'+job+'.json'))}
    pairs=defaultdict(list)
    for trial in report['trials']:
        c=plan[trial['case']]
        if not trial['used'] or c['key'] not in ('WE','WQ') or c['robust']['explore']>=3:
            continue
        require(c['split']=='train' and not trial['budget_cut'], 'invalid cohort')
        rel='results/'+c['name']
        with np.load(path(rel+'.credit.npz'),allow_pickle=False) as z:
            pairs[c['robust']['noise']].append((c,dict(z),path(rel+'.npz')))
    require(pairs,'no paired decisions')
    return [pair(items,stand) for items in pairs.values()]


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__)
    cli.add_argument('folders',nargs='+',type=Path)
    for folder in cli.parse_args().folders:
        rows=run(folder)
        print(folder.name,len(rows),flush=True)
        (folder/'checks/walk-support.json').write_text(json.dumps(rows,indent=1,allow_nan=False)+'\n')
