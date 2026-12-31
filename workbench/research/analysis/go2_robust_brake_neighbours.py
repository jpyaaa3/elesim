"""Replay both actions around all four train draws whose brake choice flipped success."""
from argparse import ArgumentParser
from copy import deepcopy
import json
from pathlib import Path
import shutil

import numpy as np

from .go2_robust_clock_cross import checked_path, fingerprint, read, require, replay, rescore, _check
from .go2_robust_acceptance_contribution import contrast
from ..experiments.go2_robust_reserve_cases import _hashes, _scoring

PINS={
    'xc04':'03cce4d4a6d8211f8aa8001452263bd427924c9acbad5afc84e73bc6dc2d8359',
    'zq02':'b5deef221734c87f0838d0140aaaf53d40cfdcbefdf7c311ef3c0feaf1aef92b',
    'zq03':'21c88d6b010f87bfbb103aa300fc2eeb1896f3111ea806c2351abfe180ee334b'}
DRAWS=(('xc04','WQ',387),('zq02','AE',383),('zq03','AE',394),('zq03','AQ',389))


def offset(c,delta,job):
    require(c['split']=='train' and c['robust']['explore']==3 and not c['dynamic']
            and not c['switch'] and delta in (-2,2),'not an isolated release')
    trial=deepcopy(c)
    for field in ('boot','training_limit','train_block','train_budget','train_reserve','train_slot'):
        del trial[field]
    trial['name']=('early-' if delta<0 else 'late-')+c['name']
    trial['robust']['path']=f'/trial/plans/{job}.npz'
    trial['n']+=delta
    trial.update(_hashes(trial),windows=_scoring(trial))
    require(trial['environment_hash']==c['environment_hash'] and
            trial['command_hash']!=c['command_hash'],'changed release environment')
    return trial


def register(folder,stage=False):
    require(folder.name=='rn01','unknown draw')
    groups=[]
    for job,key,n in DRAWS:
        parent=folder.parent/job
        plan=read(checked_path(parent,f'plans/{job}.json',PINS[job]))
        src=[c for c in plan if c['key']==key and c['n']==n and c['robust']['explore']==3
             and not c['train_reserve']]
        require(len(src)==2 and {c['robust']['sign'] for c in src}=={-1,1},'incomplete pair')
        pins={name:sha for sha,name in (line.split() for line in (parent/'logs'/(job+'.outputs')).read_text().splitlines())}
        group=[]
        for trial in src:
            rel='results/'+trial['name']+'.npz'
            path=checked_path(parent,rel,pins[rel])
            with np.load(path) as z:
                c=json.loads(str(z['case']))
                require(str(z['plan_hash'])==PINS[job],'unregistered source')
            model='results/nominal-1216202-v1.npz' if job=='xc04' else 'plans/initial.npz'
            policy=parent/model
            expected=dict(trial,robust=dict(trial['robust'],sha256=fingerprint(policy),
                          path='/out/nominal-1216202-v1.npz' if job=='xc04' else '/trial/plans/initial.npz'),
                          training_limit=n+220,boot=True)
            require(c==expected,'different training record')
            dest=folder/'plans'/(job+'.npz')
            if stage:
                shutil.copyfile(policy,dest)
            checked_path(folder,'plans/'+dest.name,c['robust']['sha256'])
            group.append((c,path))
        groups.append((job,group))
    return groups, [offset(c,d,job) for d in (-2,2) for job,group in groups for c,_ in group]


def match(a,b,end):
    for field in ('arm_target','rl_clock','domain_gyro_noise','robust_feedback','write','rl_sensors'):
        np.testing.assert_array_equal(a[field][:end],b[field][:end],err_msg=field)
    np.testing.assert_array_equal(a['rows'][:end+1,:56],b['rows'][:end+1,:56])
    np.testing.assert_array_equal(a['domain_force'],b['domain_force'])


def audit(folder, *, originals_only=False):
    groups,cases=register(folder)
    plan=folder/'plans/rn01.json'
    require(read(plan)==cases,'changed neighbours')
    with np.load(folder/'src/home_gait/loaded_stand.npz') as z:
        stand=dict(z)
    out=[]
    for job,group in groups:
        centre=group[0][0]['n']
        histories={}
        for d in ((0,) if originals_only else (0,-2,2)):
            results={}
            for original,base in group:
                c=original if not d else dict(offset(original,d,job),boot=True)
                path=base if not d else folder/'results'/(c['name']+'.npz')
                with np.load(path) as data:
                    z=dict(data)
                require(str(z['plan_hash'])==(PINS[job] if not d else fingerprint(plan)),'wrong plan')
                info=_check(z,c,learned=True)
                err=replay(z,c,folder/'plans'/(job+'.npz'),stand['feet'])
                score=rescore(path,c,stand,'training')
                opt,=[o for o in z['rl_options'] if o[1]==3 and o[4]==.5]
                act=int(opt[2])
                require(act not in results,'repeated decision')
                histories[d,act]=z
                if d:
                    match(histories[0,act],z,min(centre,c['n']))
                results[act]=dict(sha256=fingerprint(path),status=score['status'],reason=score['reason'],
                                  hold=score.get('final_hold'),issues=info['issues'],replay=err)
            match(histories[d,0],histories[d,1],centre+d)
            effect=contrast(histories[d,1],histories[d,0],role='off',shared_weights=False)
            require(effect['first_write'] is not None and effect['first_write']>=centre+d
                    and effect['next_tick'],'missing brake change')
            if not d:
                require(results[0]['status']!=results[1]['status'],'not an original reversal')
            out.append(dict(job=job,key=c['key'],centre=centre,delta=d,effect=effect,
                            off=results[0],on=results[1]))
    return out


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    folder=parser.parse_args().folder
    rows=audit(folder)
    (folder/'checks/neighbours.json').write_text(json.dumps(rows,indent=2,allow_nan=False)+'\n')
    for r in rows:
        print(r['key'],r['centre'],r['delta'],r['off']['status'],r['on']['status'])
