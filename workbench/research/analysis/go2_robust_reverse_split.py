"""Isolate why SE loses its fixed-controller success only on the second seed."""
import argparse
import json
from pathlib import Path
import shutil

import numpy as np

from .go2_robust_phase_intervention import PHASES, verify_effect, replay, delivered, rescore
from .go2_robust_acceptance_registry import fingerprint, checked_path, read, require

PINS={
    'zv01':('13cf857d7848ce1777271066c69b8ffaa2e18578b133455ecb7121c3003fac1b',
            'bd6184555447ac7d9653b11fb9540061ca8dccbbfb4dd02d7c2de7bb3b257a89'),
    'zv05':('8a89d0381c50b4ba440745f4dff1a8bb6a94e737d08231d6b25a9bcfc97143d9',
            '827051f9c2a1e0f48a54b9b3f18fa4bceadb2cdee9f380be72f3b1890846bf5d')}


def registration(folder,stage=False):
    rows=[]
    for index,(job,(manifest,score)) in enumerate(PINS.items()):
        parent=folder.parent/job
        plan=read(checked_path(parent,f'plans/{job}.json',manifest))
        scores=read(checked_path(parent,'checks/assessment.json',score))['rows']
        for actor in range(1,3):
            name=f'{job}-2-zq0{index*2+actor}'
            case,=[c for c in plan if c['name']==name]
            require(case['key']=='SE' and case['pose']=='capture' and case['n']==387
                    and case['split']=='development' and 'ablate' not in case,'wrong SE')
            role=('dr' if actor==1 else 'nominal')+'-'+str(1216201+index)
            item,=[q for q in scores if q['condition']=='2' and q['role']==role]
            base=checked_path(parent,'results/'+name+'.npz',item['sha256'])
            spec=case['robust']
            rel='plans/'+Path(spec['path']).name
            policy=checked_path(parent,rel,spec['sha256'])
            if stage:
                shutil.copyfile(policy,folder/rel)
            checked_path(folder,rel,spec['sha256'])
            rows.append((case,item,base))
    for offset in range(len(PHASES)):
        for i,(case,item,base) in enumerate(rows):
            phase=PHASES[(i+offset)%len(PHASES)]
            yield dict(case,name=case['name']+'-'+phase,ablate=phase),item,base


def audit(folder):
    trials=list(registration(folder))
    manifest=folder/'plans/re01.json'
    require(read(manifest)==[c for c,_,_ in trials],'changed SE plan')
    with np.load(folder/'src/home_gait/loaded_stand.npz') as raw:
        stand=dict(raw)
    out=[]
    for c,item,base in trials:
        result=folder/'results'/(c['name']+'.npz')
        with np.load(result) as data, np.load(base) as original:
            raw=dict(data)
            require(json.loads(str(raw['case']))==dict(c,boot=True)
                    and str(raw['plan_hash'])==fingerprint(manifest),'case mismatch')
            delivered(raw,c)
            err=replay(raw,c,folder/'plans'/Path(c['robust']['path']).name,stand['feet'])
            effect=verify_effect(dict(original),raw,c['ablate'],c['n'])
        score=rescore(result,c,stand,c['ablate'])
        for field in ('initial_hash','environment_hash','command_hash'):
            require(score[field]==item[field],'changed '+field)
        out.append(dict(name=c['name'],sha256=fingerprint(result),effect=effect,
                        score=score,prior=item['status'],replay=err))
    return out


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    folder=parser.parse_args().folder
    rows=audit(folder)
    (folder/'checks/reverse-split.json').write_text(json.dumps(rows,indent=2,allow_nan=False)+'\n')
    for r in rows:
        print(r['name'],r['effect']['first_write'],r['score']['status'],r['score']['reason'])
