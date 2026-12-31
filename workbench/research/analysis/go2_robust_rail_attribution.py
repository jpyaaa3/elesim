"""Separate encoder position and signed velocity at the first actual motor split."""
from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np

from .go2_robust_acceptance_registry import checked_path, fingerprint, read, require
from .go2_robust_acceptance_contribution import contrast
from .go2_robust_training_audit import RobustControl, observed_outputs, replay
from ..experiments import go2_robust_rail as rail


def first(a,b):
    k=np.flatnonzero(np.any(a!=b,axis=1))
    return int(k[0]) if k.size else None


def isolate(z,c,model,feet):
    original=replay(z,c,model,feet,return_estimate=True)
    shifts={}
    for name,cols in [('position',[-5]),('velocity',[-6]),('neither',[-6,-5])]:
        runner=RobustControl(dict(c['robust'],path=str(model)),feet)
        runner.actor.w[:,cols]=0.
        output=observed_outputs(z,runner,'context')
        a,b=original['rl_options'],output['rl_options']
        np.testing.assert_array_equal(a[:,:2],b[:,:2])
        np.testing.assert_array_equal(a[:,7:],b[:,7:])
        changed=a[a[:,2]!=b[:,2]]
        t=first(original['robust_targets'][:,38:],output['robust_targets'][:,38:])
        if t is not None:
            require(len(changed) and t>=changed[0,0],'premature target')
        shifts[name]=dict(first_target=t,flips=len(changed))
    return shifts


def analyze(folder):
    report=read(folder/'checks/contrast.json')
    require(fingerprint(folder/'plans/ra03.json')==report['plan'] and
            len(report['rows'])==8,'wrong rail cohort')
    with np.load(folder/'src/home_gait/loaded_stand.npz') as raw:
        feet=raw['feet']
    details=[]
    with rail.active():
        for i,pair in enumerate(report['rows']):
            def load(role):
                file=checked_path(folder,f'results/sweep-{i}--{role}.npz',pair[role]['sha256'])
                with np.load(file,allow_pickle=False) as raw:
                    return dict(raw)
            z,masked=load('trained'),load('masked')
            c=json.loads(str(z['case']))
            require(c['split']=='development' and str(z['plan_hash'])==report['plan'],'not public')
            key=contrast(z,masked,role='off',shared_weights=False)
            k=key['first_write']
            require(k is not None and key==pair['masked']['motor_effect'] and
                    key['first_load_response']==key['first_response']==k+1,'not motor-causal')
            model=checked_path(folder,'plans/trained.npz',c['robust']['sha256'])
            w,_,_=rail.ctx.load(model,c['robust']['sha256'])
            shifts=isolate(z,c,model,feet)
            require(shifts['neither']['first_target']==k,'masked output mismatch')
            sensor=z['rl_sensors'][k]
            q,v=map(float,sensor[[2,14]])
            contributions=[]
            for option in z['rl_options'][z['rl_options'][:,0]==k]:
                x=option[7:]
                np.testing.assert_allclose(x[-6:-4],rail.inputs(q,v),atol=1e-7,rtol=0)
                h=rail.ctx.head(int(option[1]),x)
                weight=w[h]
                pos,vel=weight[-6:-4]*x[-6:-4]
                base=weight@x-pos-vel
                np.testing.assert_allclose(option[3],base+pos+vel,rtol=0,atol=1e-9)
                if (base>0)!=(option[2]>0):
                    contributions.append(dict(head=h,base=base,position=pos,velocity=vel,total=option[3]))
            require(contributions,'unexplained motor difference')
            details.append(dict(trial=i,key=c['key'],tick=k,sample=int(sensor[1]),position_mm=q*1000,
                                velocity_mm_s=v*1000,terms=contributions,recorded_sensor_replay=shifts))
    return details


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    folder=parser.parse_args().folder
    rows=analyze(folder)
    (folder/'checks/encoder-effect.json').write_text(json.dumps(rows,indent=2,allow_nan=False)+'\n')
    for r in rows:
        print(r['trial'],r['tick'],[s['first_target'] for s in r['recorded_sensor_replay'].values()],r['terms'])
