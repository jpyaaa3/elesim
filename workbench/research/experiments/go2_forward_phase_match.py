"""Fit the last entry half-stride to measured cruise phase using local finite differences."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.optimize import lsq_linear

from go2_forward_entry_ppo import BANKS, measure
from go2_path28_gate import centered_pass


def reference(path):
    with np.load(path) as trace:
        assert np.all(trace['stop_ticks']>=720)
        w,x,y,z=np.moveaxis(trace['state'][:,:,3:7],-1,0)
        yaw=np.rad2deg(np.unwrap(np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z)),axis=0))
        # Last twenty complete cycles; phase 12 is the handover phase.
        ticks=np.arange(252,720,24)
        center=np.stack([yaw[t-11:t+13].mean(0) for t in ticks])
        loads=trace['foot_loads_n'][2*ticks-1]
        if not np.all(loads.sum(2)>0):
            raise ValueError('Cruise reference contains flight at handover')
        diag=loads[:,:,[0,3]].sum(2)/loads.sum(2)
        values=np.stack((yaw[ticks]-center,(yaw[ticks]-yaw[ticks-1])/.02,diag),axis=-1)
    return np.percentile(values.reshape(-1,3),[10,50,90],axis=0)


def policy(seed, parameters):
    # Two overlapping lobes. Dimensions are centimetres at unit basis weight.
    vals=parameters.reshape(2,6)*.01
    xyz=np.zeros((2,4,3))
    xyz[:,:,0]=vals[:,:4]
    xyz[:,:,1]=vals[:,4,None]
    xyz[:,:,2]=vals[:,5,None]*[1,-1,-1,1]
    return dict(seed,final_entry_offsets_m=xyz.tolist())


def observations(rows):
    keys=('entry_handover_yaw_deg','entry_handover_yaw_rate_deg_s','entry_diagonal_share')
    return np.asarray([[float(row[k]) for k in keys] for row in rows]).reshape(-1,4,3)


def deviation(obs, target, scale):
    # A no-contact sample has no defined load share and fails the matching gate.
    return np.nan_to_num((obs-target)/scale,nan=100.)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('original','parent','reference','actor','direct','out'):
        parser.add_argument(name,type=Path)
    parser.add_argument('--evaluate-frozen',action='store_true',help='Evaluate a previously fitted candidate')
    args=parser.parse_args()
    load=lambda p: json.loads(p.read_text())
    original,parent,direct=map(load,(args.original,args.parent,args.direct))
    if args.evaluate_frozen:
        fitted=load(args.out/'fitted.json')
        candidates=load(args.out/'selection/input.json')
        evaluate(args,original,parent,direct,fitted,np.loadtxt(args.out/'reference.csv',delimiter=','),candidates.index(fitted))
        return
    args.out.mkdir(exist_ok=False,parents=True)
    ref=reference(args.reference)
    np.savetxt(args.out/'reference.csv',ref,delimiter=',',header='yaw_deg,yaw_rate_deg_s,FL_RR_share')
    scale=np.maximum((ref[2]-ref[0])/2,[.25,1.,.05])
    target=ref[1]
    center=np.zeros(12)
    pool=[center.copy()]
    for it,ticks in enumerate(((65,70),(73,88),(65,70),(73,88))):
        h=.15 if it<2 else .075
        x=np.vstack((center,center+h*np.eye(12),center-h*np.eye(12)))
        folder=args.out/f'probe-{it}'
        rows,_,_=measure(folder,[policy(parent,v) for v in x],3,ticks,args.actor)
        res=deviation(observations(rows),target,scale).reshape(-1,12)
        jac=((res[1:13]-res[13:])/(2*h)).T
        # Limit local extrapolation across contact switches and regularize
        # directions that barely change the observed handover.
        solve=lsq_linear(np.vstack((jac,.5*np.eye(12))),np.r_[-res[0],np.zeros(12)],
                         bounds=(np.maximum(-1.,-3.-center),np.minimum(1.,3.-center)))
        steps=np.clip(center+np.array([.25,.5,1.])[:,None]*solve.x,-2.99,2.99)
        trials=np.vstack((center,steps,x[1+np.argmin(np.mean(res[1:]**2,axis=1))]))
        rows,_,_=measure(args.out/f'line-{it}',[policy(parent,v) for v in trials],3,ticks,args.actor)
        errs=deviation(observations(rows),target,scale)
        cost=np.mean(errs**2,axis=(1,2))+np.max(abs(errs),axis=(1,2))
        center=trials[np.argmin(cost)].copy()
        pool.extend(trials[1:].copy())
        print('direct fit',it,'loss',cost.tolist(),flush=True)
    # Freeze on disjoint calibration starts before opening the 20 evaluation starts.
    rows,_,_=measure(args.out/'selection',[policy(parent,v) for v in pool],3,(71,95),args.actor)
    obs=observations(rows)
    matched=((obs>=ref[0])&(obs<=ref[2])).all(2)
    errs=deviation(obs,target,scale)
    cost=np.mean(errs**2,axis=(1,2))+np.max(abs(errs),axis=(1,2))
    index=min(range(len(pool)),key=lambda i:(-matched[i].sum(),cost[i]))
    fitted=policy(parent,pool[index])
    (args.out/'fitted.json').write_text(json.dumps(fitted,indent=2))
    evaluate(args,original,parent,direct,fitted,ref,index)


def evaluate(args,original,parent,direct,fitted,ref,index):
    summary=[]
    for bank,ticks in BANKS.items():
        rows,entry,_=measure(args.out/'evaluation'/bank,[original,parent,fitted,direct],30,ticks,args.actor)
        obs=observations(rows)
        for j,r in enumerate(rows[:12]):
            c,i=divmod(j,4)
            m={k[7:]:float(v) for k,v in r.items() if k.startswith('path28_')}
            summary.append(dict(bank=bank,variant=('original','parent','fitted')[c],entry_pass=bool(entry[c,i]),
                                phase_match=bool(np.all((obs[c,i]>=ref[0])&(obs[c,i]<=ref[2]))),
                                walk_pass=bool(centered_pass(m,30,float(rows[12+i]['path28_speed']))),**r))
    with (args.out/'comparison.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=summary[0]);w.writeheader();w.writerows(summary)
    floor=min(float(r['cruise_m_s']) for r in summary if r['variant']=='original')
    fitted_rows=[r for r in summary if r['variant']=='fitted']
    accepted=all(r['entry_pass'] and r['walk_pass'] and r['hold_s'] and float(r['cruise_m_s'])>=floor for r in fitted_rows)
    (args.out/'decision.json').write_text(json.dumps(dict(accepted=accepted,selected=index,
                        matched=sum(r['phase_match'] for r in fitted_rows),speed_floor=floor),indent=2))


if __name__=='__main__':
    main()
