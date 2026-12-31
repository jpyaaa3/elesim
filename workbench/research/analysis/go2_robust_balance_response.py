"""Post-release load and phase divergence for registered early balance trials."""
from argparse import ArgumentParser
import json
from pathlib import Path
import numpy as np

from .go2_robust_acceptance_registry import read, checked_path, require


def first(mask):
    ids=np.flatnonzero(mask)
    return int(ids[0]) if len(ids) else None


def response(a,b,n):
    x,y=a['rows'][n:],b['rows'][n:]
    p,q=a['robust_phase'][n:],b['robust_phase'][n:]
    length=min(len(x),len(y))
    delta=np.abs(x[:length,10:14]-y[:length,10:14])
    def describe(r,ph):
        windows={}
        for leg,load in zip(('FL','FR','RL','RR'),r[30:76,10:14].T):
            ticks=np.flatnonzero(load>5.)
            windows[leg]=[[int(t[0]+30),int(t[-1]+30),float(load[t].max())]
                          for t in np.split(ticks,np.flatnonzero(np.diff(ticks)>1)+1) if len(t)]
        return dict(load_windows=windows,first_roll_limit=first(abs(r[:,4])>10.),
                    first_hold=first(ph=='hold'),ticks=len(r)-1,
                    phase_changes=[[i,str(k)] for i,k in enumerate(ph) if not i or ph[i-1]!=k])
    return dict(first_delta={str(t):first(delta.max(axis=1)>t) for t in (0,5,25)},
                phase_divergence=first(p[:length-1]!=q[:length-1]),
                before=describe(x,p),after=describe(y,q))


def audit(folder):
    rows=[]
    for record in read(folder/'checks/balance.json'):
        name=record['name']
        batch,tag=name.split('-',1)
        old=checked_path(folder.parent/batch,'results/'+tag+'.npz',record['prior'])
        new=checked_path(folder,'results/'+name+'.npz',record['after']['sha'])
        with np.load(old) as a,np.load(new) as b:
            case=json.loads(str(b['case']))
            n=case['n']
            require(case['split']=='development' and case['name']==name,'unexpected case')
            r=response(a,b,n)
            changed=record['effect']['first_write']
            if changed is not None:
                require(n+r['first_delta']['0']>changed,'premature load change')
            rows.append(dict(name=name,key=case['key'],passed_before=record['passed_before'],
                             passed_after=record['after']['passed'],**r))
    return rows


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    folder=parser.parse_args().folder
    rows=audit(folder)
    (folder/'checks/balance-response.json').write_text(json.dumps(rows,indent=1,allow_nan=False)+'\n')
    print(len(rows),sum(r['passed_before'] for r in rows),sum(r['passed_after'] for r in rows))
