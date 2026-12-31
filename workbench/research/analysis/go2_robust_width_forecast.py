"""Can an eight-tick history separate natural recovery from a lasting width deficit?"""
from argparse import ArgumentParser
from pathlib import Path
import json
import numpy as np

from .go2_robust_acceptance_registry import checked_path, read, require
from .go2_robust_stand_deltas import diagnose, reference
from .go2_robust_pair_width import active
from ..experiments.go2_robust_shape_guard import geometry, projected_shape


def remaining(feedback, clocks, target, k, horizon):
    """Project the two axle deficits, using joint/foot capture times only."""
    if k<8 or horizon<0:
        return None
    ticks=np.asarray(clocks[k-8:k+1])[:,0]
    unique,index=np.unique(ticks,return_index=True)
    if len(unique)<5 or unique[-1]-unique[0]<6:
        return None
    feet=np.asarray(feedback[k-8:k+1])[index,40:].reshape(-1,4,3)
    span=np.linalg.norm(feet[:,::2]-feet[:,1::2],axis=2)
    error=1000*(np.linalg.norm(target[::2]-target[1::2],axis=1)-span)
    # A shrinking gap decays exponentially under a damped servo. Avoid
    # extrapolating through zero or forecasting further divergence.
    log=np.log(np.maximum(error,1.))
    centered=unique-unique.mean()
    rate=centered@log/(centered@centered)
    return error[-1]*np.exp(np.minimum(rate,0.)*(horizon+k-unique[-1]))


def analyze(folder):
    job=folder.name
    reg=read(folder/'checks/training.json')
    def source(rel):
        return checked_path(folder,rel,reg['files'][job+'/'+rel])
    with np.load(source('src/home_gait/loaded_stand.npz')) as z:
        stand=dict(z)
    rows=[]
    for draw in read(folder/'checks/veto-credit.json')['rows']:
        for choice in ('off','on'):
            item=draw[choice]
            with np.load(source('results/'+item['name']+'.npz')) as z:
                c=json.loads(str(z['case']))
                n=c['n']
                require(c['name']==item['name'] and c['split']=='train' and n==item['release'],'unexpected sample')
                ref=reference(z,c,stand)
                r=z['rows'][n:]
                deadline=diagnose(r,ref,121) if len(r)>121 else None
                obs,clock=z['robust_feedback'],z['rl_clock']
                trace=active(dict(robust_feedback=obs,rl_clock=clock,robust_phase=z['robust_phase']),stand['feet'])
                forecasts=[]
                for k in trace[:,0].astype(int):
                    require(97<=k-n<120,'outside release window')
                    pred=remaining(obs,clock,stand['feet'],k,121-(k-n))
                    if pred is not None:
                        forecasts.append([int(k-n),*pred.tolist()])
                shape=geometry(obs,clock,z['robust_phase'],stand['feet'],n)
                rows.append(dict(name=c['name'],choice=choice,passed=item['passed'],reason=item['reason'],
                                 geometry=shape,projected_shape=projected_shape(shape,clock,n),
                                 deadline=deadline,triggered=bool(len(trace)),predictions=forecasts))
    require(len(rows)==128,'incomplete cohort')
    return rows


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    root=parser.parse_args().root
    for i in range(1,5):
        folder=root/f'zq0{i}'
        rows=analyze(folder)
        (folder/'checks/width-forecast.json').write_text(json.dumps(rows,indent=1,allow_nan=False)+'\n')
        for key in ('triggered','projected'):
            selected=[r for r in rows if (r['triggered'] if key=='triggered' else any(max(p[1:])>20 for p in r['predictions']))]
            print(folder.name,key,len(selected),sum(x['passed'] for x in selected),
                  sum('footprint_mm' in (x['deadline'] or {}) for x in selected),
                  sum('footprint_mm' in (x['deadline'] or {}) for x in rows),flush=True)
