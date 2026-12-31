"""Ablate one action interval at a time on the exposed turning regression."""
from argparse import ArgumentParser
from pathlib import Path
import json
import numpy as np

from .go2_robust_acceptance_registry import PHASES, checked_path, fingerprint, read, require
from .go2_robust_acceptance_trials import rescore
from .go2_robust_phase_intervention import verify_effect
from .go2_robust_switch_pair import registration, sensors
from .go2_robust_switch_attribution import lifts
from .go2_robust_training_audit import replay

SCORES='4674b0317a7794dce7bbea4b4b577927914c68fbb8b9a8e6290cf5d5d68b4df9'
CASES=('T01r1-D2-WQ','T11r1-D2-WQ','T01r1-D2-WE')


def plan(root):
    folder=root/'cr02'
    _,rows=registration(folder)
    report=read(checked_path(folder,'checks/switch.json',SCORES))
    require(report['plan']==fingerprint(folder/'plans/cr02.json') and
            rows==read(folder/'plans/cr02.json'),'changed reference trials')
    out=[]
    for stage in PHASES:
        for parent in CASES:
            c,=[x for x in rows if x['name']=='cr02-'+parent+'--dr']
            out.append(dict(c,name='xp14-'+parent+'--'+stage,ablate=stage))
    require(len(out)==12,'unexpected phase coverage')
    return out


def audit(folder):
    base=folder.parent/'cr02'
    cases=plan(folder.parent)
    path=folder/'plans/xp14.json'
    require(read(path)==cases,'changed ablation schedule')
    parents={x['condition']:x['scores']['dr'] for x in read(base/'checks/switch.json')['rows']}
    ref='src/home_gait/loaded_stand.npz'
    with np.load(checked_path(folder,ref,fingerprint(base/ref)),allow_pickle=False) as z:
        stand=dict(z)
    out=[]
    for c in cases:
        name=c['name']
        stage=c['ablate']
        parent=parents[c['parent']]
        weights=checked_path(folder,'plans/'+Path(c['robust']['path']).name,c['robust']['sha256'])
        source=checked_path(base,'results/cr02-'+c['parent']+'--dr.npz',parent['sha256'])
        file=folder/'results'/(name+'.npz')
        with np.load(file,allow_pickle=False) as z:
            raw=dict(z)
        require(json.loads(str(raw['case']))==c and str(raw['plan_hash'])==fingerprint(path)
                and str(raw['rl_checkpoint'])==fingerprint(weights),'unregistered trace')
        sensors(raw,c)
        error=replay(raw,c,weights,stand['feet'])
        with np.load(source,allow_pickle=False) as old:
            effect=verify_effect(dict(old),raw,stage,c['n'])
        score=rescore(file,c,stand,stage)
        require(score['independent'] and score['solver_free'],'solver dependency')
        for field in ('initial_hash','environment_hash','command_hash'):
            require(score[field]==parent['motion'][field],'different comparison input')
        out.append(dict(name=name,sha256=fingerprint(file),score=score,original=parent['passed'],
                        replay=error,phase=stage,effect=effect,lifts=lifts(raw)))
    return out


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    folder=parser.parse_args().folder
    result=audit(folder)
    (folder/'checks/phase.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
