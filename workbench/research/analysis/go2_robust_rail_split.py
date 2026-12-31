"""Physical single-encoder ablations of the fixed public rail policy."""
from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np

from .go2_robust_rail_attribution import checked_path, fingerprint, rail, read, require, contrast, replay
from .go2_robust_acceptance_trials import check_condition, rescore
from .go2_robust_training_sensors import _check


def registration(folder,stage=False):
    prior=folder.parent/'ra03'
    ledger=read(prior/'checks/contrast.json')
    manifest=checked_path(prior,'plans/ra03.json',ledger['plan'])
    rows=[c for c in read(manifest) if c['name'].endswith('--trained')]
    require(len(rows)==8 and folder.name=='ra05','wrong rail group')
    specs={}
    with rail.active():
        src=rows[0]['robust']
        w,v,n=rail.ctx.load(prior/'plans/trained.npz',src['sha256'])
        require(n==3 and rail.FEATURES[-6:-4]==('slide_m_from_home_div_0.12','slide_mps_div_0.25'),
                'wrong rail features')
        for role,drop in [('position',-5),('velocity',-6)]:
            weight=w.copy()
            weight[:,drop]=0.
            path=folder/'plans'/(role+'.npz')
            if stage and not path.exists():
                rail.ctx.save(path,weight,v,n)
            sha=fingerprint(path)
            a,b,step=rail.ctx.load(path,sha)
            require(np.array_equal(weight,a) and np.array_equal(b,v) and step==n,'changed weights')
            specs[role]=dict(src,path='/trial/plans/'+path.name,sha256=sha)
    out=[]
    for i,c in enumerate(rows):
        require(c['split']=='development' and c['name']==f'sweep-{i}--trained' and
                c['robust']==src and 'ablate' not in c,'unexpected source')
        for role in list(specs)[::1-2*(i%2)]:
            out.append(dict(c,name=f'split-{i}--{role}',robust=specs[role]))
    return out


def audit(folder):
    cases=registration(folder)
    prior=folder.parent/'ra03'
    ledger=read(prior/'checks/contrast.json')
    predictions=read(prior/'checks/encoder-effect.json')
    manifest=folder/'plans/ra05.json'
    require(read(manifest)==cases and len(predictions)==8,'unexpected cohort')
    with np.load(folder/'src/home_gait/loaded_stand.npz') as raw:
        stand=dict(raw)
    out=[]
    with rail.active():
        for j,c in enumerate(cases):
            i=j//2
            role=c['name'].split('--')[1]
            base=ledger['rows'][i]['trained']
            with np.load(checked_path(prior,f'results/sweep-{i}--trained.npz',base['sha256'])) as raw:
                z=dict(raw)
            case=dict(c,boot=True)
            check_condition(json.loads(str(z['case'])),case)
            path=folder/'results'/(c['name']+'.npz')
            with np.load(path,allow_pickle=False) as raw:
                b=dict(raw)
            require(str(b['plan_hash'])==fingerprint(manifest),'wrong split plan')
            info=_check(b,case,learned=True)
            err=replay(b,case,folder/'plans'/(role+'.npz'),stand['feet'])
            motion=rescore(path,case,stand,role)
            require(motion['solver_free'] and motion['independent'],'solver dependence')
            effect=contrast(z,b,role='off',shared_weights=False)
            tick=predictions[i]['recorded_sensor_replay'][role]['first_target']
            require(predictions[i]['trial']==i and effect['first_write']==tick,'changed encoder effect')
            if tick is None:
                for field in ('rows','write','robust_targets'):
                    np.testing.assert_array_equal(z[field],b[field])
            else:
                require(effect['next_tick'],'unconfirmed physical effect')
                np.testing.assert_array_equal(z['rl_sensors'][:tick+1],b['rl_sensors'][:tick+1])
            out.append(dict(trial=i,role=role,sha256=fingerprint(path),replay=err,issues=info['issues'],
                            passed=motion['status']=='PASS' and not info['issues'],motion=motion,effect=effect))
    return out


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    folder=parser.parse_args().folder
    rows=audit(folder)
    (folder/'checks/rail-split.json').write_text(json.dumps(rows,indent=2,allow_nan=False)+'\n')
