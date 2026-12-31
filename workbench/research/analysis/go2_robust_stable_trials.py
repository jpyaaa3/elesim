"""Paired GPU development comparison against walking-first actors, without selection."""
from argparse import ArgumentParser
import json
from pathlib import Path
import numpy as np

from .go2_robust_stable_policy import StablePolicy, RobustControl, observed_outputs, GROUPS
from .go2_robust_acceptance_registry import read,checked_path,fingerprint,require
from .go2_robust_acceptance_trials import rescore
from .go2_robust_training_audit import delivered
from .go2_robust_training_sensors import _check
from .go2_robust_refit_compare import response
from .go2_robust_order_effect import deadline

PREFIX='11cc9666d37ee6489ceb36395fcc78091dc4e37c0836041ae3602662c078459a'
MODELS={'xc01':'a57b3753e485dceabd087056f2d65ecb84bf494851772eb351ec5b42dfac2a02',
        'xc02':'f1f6354a1b3d89db7ab54bd88d1424d565ec3e795db0fe777224ed8f7705042a'}


FULL_PREFIX = 'c979bbf06a32d7589dcccc25ddf3a74463d6e827b5a6ae1a3add05b6abc03070'
FULL_MODELS = {'xc01': 'b52a7038dee06249c9085acf92ca49ea48a81a531073a332d846e3ab5f17a641', 'xc02': '3b118d164eea65c87d67aa4a791ccd4a3f877d6d5d7163f2bafc207873f7cd55', 'xc03': '51a22220eb8e661444b6eb31066d1760ce4ee0897019a46597fb670d7bfd0c64', 'xc04': 'bfa7ed350f684fdad19f96b328b148da78a5371213a9e374e7657a1fb0b9b799'}


def models(folder):
    if folder.name.startswith('zc'):
        start=1 if int(folder.name[2:])<=4 else 3
        return {f'xc{i:02d}':FULL_MODELS[f'xc{i:02d}'] for i in (start,start+1)}
    return MODELS


def parents(folder):
    root=folder.parent
    full = folder.name.startswith('zc')
    prefix = 'zc' if full else 'zs'
    index = tuple(f'{prefix}{j:02d}' for j in range(1,9 if full else 5)).index(folder.name)
    i = index % 4
    batch = GROUPS['aligned' if index < 4 else 'second'][i]
    directory, digest = ('consensus',FULL_PREFIX) if full else ('stable',PREFIX)
    preflight=read(checked_path(root,'checks/'+directory+'/prefix.json',digest))
    source=root/batch
    path=source/'plans'/(batch+'.json')
    cases=[c for c in read(path) if 'ablate' not in c]
    require(len(cases)==(12,14,4,10)[i],'wrong exposure')
    for c in cases:
        row,=[r for r in preflight if r['batch']==batch and r['name']==c['name']]
        file=checked_path(source,'results/'+c['name']+'.npz',row['sha'])
        job=row['job']
        require(c['split']=='development' and c['robust']['path']=='/trial/plans/'+job+'.npz',
                'different training branch')
        with np.load(file,allow_pickle=False) as raw:
            require(str(raw['plan_hash'])==fingerprint(path) and json.loads(str(raw['case']))==dict(c,boot=True),
                    'changed parent')
        yield c,file,row


def plan(folder):
    return [dict(c,robust=dict(c['robust'],sha256=models(folder)[r['job']]))
            for c,_,r in parents(folder)]


def score(file,case,trace,stand):
    if case.get('suite')=='E2':
        issues=_check(trace,dict(case,boot=True),learned=True)['issues']
    else:
        delivered(trace,case)
        issues=[]
    m=rescore(file,case,stand,'candidate')
    require(m['solver_free'] and m['independent'],'solver involvement')
    return dict(passed=m['status']=='PASS' and not issues,sha=fingerprint(file),issues=issues,
                motion=m,settling=deadline(trace,case,stand))


def audit(folder):
    registry=folder/'plans'/(folder.name+'.json')
    cases=plan(folder)
    require(read(registry)==cases,'different plan')
    rows=[]
    for c,(parent,p,record) in zip(cases,parents(folder),strict=True):
        job=record['job']
        ref='src/home_gait/loaded_stand.npz'
        with np.load(checked_path(folder,ref,fingerprint(p.parents[1]/ref)),allow_pickle=False) as z:
            stand=dict(z)
        model=checked_path(folder,'plans/'+job+'.npz',models(folder)[job])
        f=folder/'results'/(c['name']+'.npz')
        with np.load(f,allow_pickle=False) as z,np.load(p,allow_pickle=False) as old:
            raw=dict(z)
            require(str(raw['rl_checkpoint'])==models(folder)[job] and str(raw['plan_hash'])==fingerprint(registry)
                    and json.loads(str(raw['case']))==dict(c,boot=True),'changed trial')
            runner=RobustControl({'mode':'zero'},stand['feet'])
            runner.actor=StablePolicy(dict(c['robust'],path=str(model)))
            estimate=observed_outputs(raw,runner,'context')
            for k in ('rl_options','robust_targets','robust_policy_raw'):
                np.testing.assert_allclose(estimate[k],raw[k],rtol=1e-9,atol=1e-9)
            for k in ('rl_clock','rl_index'):
                np.testing.assert_array_equal(estimate[k],raw[k])
            if folder.name.startswith('zc'):
                from .go2_robust_acceptance_contribution import contrast
                require(runner.actor.full,'missing walk consensus')
                effect=contrast(dict(old),raw,role='off',shared_weights=False)
                if effect['first_write'] is None:
                    for field in ('rows','write','fault'):
                        np.testing.assert_array_equal(old[field],raw[field])
            else:
                effect=response(dict(old),raw,c['n'])
            require(effect['first_write'] is None or effect['next_tick'],'no immediate physical response')
            require(effect['first_write'] is None or effect['first_write']>=record['first_target'],
                    'earlier than preflight')
            if record['first_target'] is None:
                np.testing.assert_array_equal(old['robust_targets'],raw['robust_targets'])
            item=dict(name=c['name'],actor=job,effect=effect,expected_target=record['first_target'])
            for role,file,case,trace in [('before',p,parent,dict(old)),('after',f,c,raw)]:
                item[role]=score(file,case,trace,stand)
            rows.append(item)
    return rows


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    folder=parser.parse_args().folder
    rows=audit(folder)
    (folder/'checks/stable.json').write_text(json.dumps(rows,allow_nan=False,indent=2)+'\n')
    for row in rows:
        print(row['name'],row['effect']['first_write'],row['before']['passed'],row['after']['passed'])
