"""Cross WE release and delay transition clocks on the existing public V2 draw."""
from argparse import ArgumentParser
from copy import deepcopy
import json
from pathlib import Path
import shutil

import numpy as np

from .go2_robust_acceptance_registry import checked_path, fingerprint, read, require
from .go2_robust_acceptance_trials import rescore
from .go2_robust_phase_exposure import trace, first
from .go2_robust_training_audit import replay
from .go2_robust_training_sensors import _check
from ..experiments.go2_robust_reserve_cases import _hashes, _validate_sensors

PLAN = '21c88d6b010f87bfbb103aa300fc2eeb1896f3111ea806c2351abfe180ee334b'


def crossed(source):
    require(len(source)==4, "incomplete crossing")
    cases = []
    for index, c in enumerate(source):
        partner = source[index ^ 2]
        require(c['split']=='train' and c['key']=='WE' and not c['events'] and not c['dynamic']
                and c['n']==(359 if index<2 else 383) and c['robust']['explore']==3,
                'unexpected release')
        trial = deepcopy(c)
        for field in ('train_block','train_budget','train_slot','train_reserve'):
            del trial[field]
        trial.update(name='cross-'+c['name'], split='development')
        trial['physical']['delay_ticks'] = deepcopy(partner['physical']['delay_ticks'])
        trial.update(_hashes(trial))
        _validate_sensors(trial)
        require(trial['command_hash']==c['command_hash'] and
                trial['environment_hash']==partner['environment_hash']!=c['environment_hash'],
                'changed more than sensor schedule')
        cases.append(trial)
    return cases


def register(folder, stage=False):
    require(folder.name=='yd01','unexpected batch')
    parent=folder.parent/'zq03'
    source=read(checked_path(parent,'plans/zq03.json',PLAN))[32:36]
    sha=source[0]['robust']['sha256']
    if stage:
        shutil.copyfile(checked_path(parent,'plans/initial.npz',sha),folder/'plans/initial.npz')
    checked_path(folder,'plans/initial.npz',sha)
    return source, crossed(source)


def audit(folder):
    source,cases=register(folder)
    plan=folder/'plans/yd01.json'
    require(cases==read(plan),'changed release study')
    parent=folder.parent/'zq03'
    with np.load(folder/'src/home_gait/loaded_stand.npz',allow_pickle=False) as data:
        stand=dict(data)
    pins={name:sha for sha,name in (line.split() for line in
          (parent/'logs/zq03.outputs').read_text().splitlines())}
    out=[]
    histories={}
    for index,c in enumerate(source+cases):
        original=index<4
        rel='results/'+c['name']+'.npz'
        path=checked_path(parent,rel,pins[rel]) if original else folder/rel
        expected=dict(c,boot=True)
        if original:
            expected['training_limit']=c['n']+220
        with np.load(path,allow_pickle=False) as data:
            z=dict(data)
        require(str(z['plan_hash'])==(PLAN if original else fingerprint(plan)), 'wrong plan')
        delivery=_check(z,expected,learned=True)
        error=replay(z,expected,folder/'plans/initial.npz',stand['feet'])
        score=rescore(path,c,stand,'training')
        opt,=[o for o in z['rl_options'] if o[1]==3 and o[4]==.5]
        key=(c['n'],c['physical']['delay_ticks']['loads'][-1][0],int(opt[2]))
        require(key not in histories,'duplicate action')
        histories[key]=trace(path,c['n'])[0]
        out.append(dict(key=key,sha256=fingerprint(path),replay=error,issues=delivery['issues'],
                        status=score['status'],reason=score['reason'],first=score['first_violation'],
                        peak_mm=score.get('brake_peak_mm'),slip_mm=score.get('brake_slip_mm'),
                        yaw_deg=score.get('brake_net_deg')))
    check_prefix(histories)
    return out


def check_prefix(histories):
    for switch in (345,369):
        base=histories[359,switch,0]
        for n in (359,383):
            for choice in (0,1):
                other=histories[n,switch,choice]
                require(all(first(x,other[k][:len(x)]) is None for k,x in base.items()),'unstable approach')
                if choice:
                    same=histories[n,switch,0]
                    require(all(first(x,other[k]) is None for k,x in same.items()),'action leaked before stop')
    a,b=(histories[359,t,0] for t in (345,369))
    require(first(a['rl_clock'],b['rl_clock'])==345 and first(a['write'],b['write'])==346
            and first(a['rows'],b['rows'])==347,'unexpected divergence')


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    folder=parser.parse_args().folder
    rows=audit(folder)
    (folder/'checks/clock-cross.json').write_text(json.dumps(rows,indent=2,allow_nan=False)+'\n')
    for row in rows:
        print(row['key'],row['status'],row['reason'],row['first'])
