"""Motor-aligned responses of matched, disclosed walking interventions."""
from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path
import json

import numpy as np

from ..experiments.go2_repair_reward import command_score, speeds
from ..experiments.go2_robust_context import matched, DECISIONS
from .go2_robust_acceptance_contribution import contrast
from .go2_robust_acceptance_registry import checked_path, read, require
from .go2_robust_return_split import split_pair
from .go2_robust_acceptance_trials import rescore


def metrics(rows, tick, command):
    """Follow the physical response to 20 writes, including the last transition."""
    u=np.asarray(command)
    require(u.shape==(3,) and np.count_nonzero(u[:2])==1 and u[2]!=0, 'compound command')
    r=rows[tick:tick+21]
    require(tick>=0 and len(r)==21, 'short response window')
    v=speeds(r)
    axis=int(u[0]==0)
    x=v[:,axis].mean()/u[axis]
    yaw=v[:,2].mean()/u[2]
    return dict(speed=x,yaw=yaw,speed_error=abs(x-1),yaw_error=abs(yaw-1),
                tracking=command_score(v,u),tilt=abs(r[1:,4:6]).max(),
                rear_load=r[1:,12:14].sum(axis=1).mean())


def analyze(folder,report):
    def source(rel):
        return checked_path(folder,rel,report['files'][folder.name+'/'+rel])
    cases={c['name']:c for c in read(source('plans/'+folder.name+'.json'))}
    with np.load(source('src/home_gait/loaded_stand.npz'),allow_pickle=False) as z:
        stand=dict(z)
    pairs=defaultdict(list)
    for trial in report['trials']:
        c=cases[trial['case']]
        if not trial['used'] or c['robust']['explore']>=3:
            continue
        require(c['split']=='train' and not c.get('switch') and not trial['budget_cut'],'training only')
        name='results/'+c['name']
        with np.load(source(name+'.credit.npz'),allow_pickle=False) as data:
            pairs[c['robust']['noise']].append((c,dict(data),source(name+'.npz')))
    rows=[]
    for noise,pair in pairs.items():
        events=[]
        require(len(pair)==2 and matched([(c,d) for c,d,_ in pair],effects=events)[1]==['',''],
                'unmatched intervention')
        pair.sort(key=lambda p:p[1]['options'][int(p[1]['experiment'][0]),2])
        (c,x,p),(_,y,q)=pair
        with np.load(p,allow_pickle=False) as a,np.load(q,allow_pickle=False) as b:
            effect=contrast(dict(a),dict(b),role='training')
            t=effect['first_write']
            require(effect['next_tick'] and t==events[0]['motor'],'unconfirmed motor response')
            row=dict(noise=noise,key=c['key'],start=t,window=t+20<=c['n'],
                     fault=[str(z['fault']) for z in (a,b)])
            idx=int(x['experiment'][0])
            row['channel']=events[0]['target']
            row['gap']=float(y['returns'][idx]-x['returns'][idx])
            row['window'] &= min(len(a['rows']),len(b['rows']))>t+20
            if row['window']:
                off,on=[metrics(z['rows'],t,c['cmd']) for z in (a,b)]
                row.update(off=off,on=on,delta={k:on[k]-off[k] for k in off})
            if min(len(x['reward']),len(y['reward']))>=c['n']:
                gains=split_pair(x,y,c['n'])
                row.update(walk=gains['walk'],brake=gains['brake'],
                           head=DECISIONS[gains['head']%len(DECISIONS)])
        for label,(case,_,file) in zip(('off','on'),pair,strict=True):
            scored=rescore(file,case,stand,'training')
            row[label+'_pass']=scored['status']=='PASS'
            row[label+'_failure']=[scored['first_violation'],scored['reason']]
            row['release']=case['n']
        rows.append(row)
    return rows


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__)
    cli.add_argument('folders',nargs='+',type=Path)
    for folder in cli.parse_args().folders:
        report=folder/'checks/training.json'
        if not report.exists() and folder.name=='xc03':
            report=folder/'checks/preliminary.json'
        rows=analyze(folder,read(report))
        result=dict(report=report.name,rows=rows)
        (folder/'checks/short-response.json').write_text(json.dumps(result,indent=1,allow_nan=False)+'\n')
        print(folder.name,len(rows),sum(x['window'] for x in rows),flush=True)
