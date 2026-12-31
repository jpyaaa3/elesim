"""Replay public transfer-duration and fitted-feedback controls against identical draws."""
from argparse import ArgumentParser
from itertools import permutations
from hashlib import sha256
import json
from pathlib import Path
import shutil

import numpy as np

from .go2_robust_acceptance_contribution import contrast
from .go2_robust_acceptance_registry import checked_path, digest, fingerprint, read, require
from .go2_robust_acceptance_trials import rescore
from .go2_robust_compare import matched_pair
from .go2_robust_decel_balance import sources
from .go2_robust_order_effect import deadline
from .go2_robust_training_audit import delivered, replay
from .go2_robust_training_sensors import _check
from ..experiments.go2_robust_repeat_plan import worker_sha, SEEDS

ROLES = ('off', 'duration', 'fitted')
ORDERS = tuple(permutations(ROLES))
JOBS = ('us01','us02','us03','us04')


def models(root):
    reports = [read(root/f'ur0{i}/checks/training.json') for i in range(1,5)]
    for i,seed in enumerate(SEEDS):
        require(matched_pair(*reports[2*i:2*i+2])==seed,'training seed')
    require(len({r['stats']['architecture'] for r in reports})==1,'different architectures')
    paths = {}
    for i,r in enumerate(reports,1):
        job=f'ur0{i}'
        require(r['stats']['updates']==3 and r['repeat']['pairs']>0 and
                r['refit']['parent']==f'xc0{i}' and r['refit']['steps']==76064,'wrong refit')
        rel='results/'+r['role']+'-v3.npz'
        paths[job]=checked_path(root/job,rel,r['stats']['actor'])
        require(r['files'][job+'/'+rel]==fingerprint(paths[job]),'unverified refit')
    return paths


def groups(folder,actors):
    require(folder.name in JOBS,'wrong repeat evaluation')
    for i,(source,old,row) in enumerate(sources(folder.parent,folder.name)):
        parent=row['actor']
        new='ur'+parent[2:]
        require(source['split']=='development' and 'ablate' not in source and
                set(source['robust'])=={'mode','path','sha256'},'exploration leaked')
        prior=checked_path(old.parents[1],'plans/'+parent+'.npz',source['robust']['sha256'])
        trials={}
        for role in ORDERS[i%len(ORDERS)]:
            key,actor=(parent,prior) if role=='duration' else (new,actors[new])
            spec=dict(source['robust'],path='/trial/plans/'+key+'.npz',sha256=fingerprint(actor))
            case=dict(source,name=source['name']+'--'+role,robust=spec)
            if role=='off':
                case['ablate']='off'
            trials[role]=(case,actor)
        yield source,old,row,trials


def stage(folder):
    plan=[]
    for _,_,_,trials in groups(folder,models(folder.parent)):
        for case,actor in trials.values():
            dest=folder/'plans'/Path(case['robust']['path']).name
            if not dest.exists():
                shutil.copyfile(actor,dest)
            require(fingerprint(dest)==case['robust']['sha256'],'ambiguous model')
            plan.append(case)
    require(plan and len(plan)==len({r['name'] for r in plan}),'duplicate public cases')
    return plan


def compare(a,b,shared=False):
    result=contrast(a,b,role='off',shared_weights=shared)
    if result['first_write'] is None:
        np.testing.assert_array_equal(a['rows'],b['rows'])
    else:
        require(result['applied'] and result['load_changed'],'missing physical effect')
    return result


def condition(source):
    return digest({k:v for k,v in source.items() if k not in ('name','robust')})


def audit(folder):
    batches=list(groups(folder,models(folder.parent)))
    registry=folder/'plans'/(folder.name+'.json')
    require(read(registry)==[c for *_,t in batches for c,_ in t.values()],'unexpected cohort')
    code=Path(__file__).resolve().parents[1]/'experiments/go2_robust_context.py'
    require(fingerprint(folder/'src'/code.name)==worker_sha(code),'unexpected policy lifetime')
    with np.load(folder/'src/home_gait/loaded_stand.npz') as data:
        stand=dict(data)
    output=[]
    for source,old,row,trials in batches:
        raw,scores={},{}
        for role,(case,_) in trials.items():
            file=folder/'results'/(case['name']+'.npz')
            spec=case['robust']
            actor=checked_path(folder,'plans/'+Path(spec['path']).name,spec['sha256'])
            with np.load(file) as data:
                z=raw[role]=dict(data)
            require(json.loads(str(z['case']))==case and str(z['plan_hash'])==fingerprint(registry)
                    and str(z['rl_checkpoint'])==spec['sha256'],'different execution')
            if case.get('suite')=='E2':
                issues=_check(z,case,learned=True,off=role=='off')['issues']
            else:
                delivered(z,case)
                issues=[]
            error=replay(z,case,actor,stand['feet'],repeat=True)
            motion=rescore(file,source,stand,'off' if role=='off' else 'candidate')
            require(motion['independent'] and motion['solver_free'],'solver dependence')
            scores[role]=dict(sha=fingerprint(file),motion=motion,replay=error,issues=issues,
                              passed=motion['status']=='PASS' and not issues,
                              settling=deadline(z,case,stand))
        with np.load(old) as previous:
            duration=compare(raw['duration'],dict(previous))
        output.append(dict(condition=condition(source),
                           off_state=sha256(raw['off']['rows'].tobytes()).hexdigest(),
                           off_write=sha256(raw['off']['write'].tobytes()).hexdigest(),
                           name=source['name'],key=source['key'],parent=row['actor'],prior=row['sha'],
                           previous_pass=row['passed'],scores=scores,duration=duration,
                           refit=compare(raw['fitted'],raw['duration']),
                           learned=compare(raw['fitted'],raw['off'],True)))
    return output


def summary(root):
    rows=[r for j in JOBS for r in read(root/j/'checks/repeat-public.json')]
    expected={r['sha'] for job in JOBS for _,_,r in sources(root,job)}
    require(len(rows)==80 and {r['prior'] for r in rows}==expected,'incomplete public replay')
    return summarize(rows)


def summarize(rows):
    conditions={r['condition'] for r in rows}
    parents=('xc01','xc02','xc03','xc04')
    require(len(conditions)==20,'not twenty physical draws')
    for key in conditions:
        same=[r for r in rows if r['condition']==key]
        require(len(same)==4 and {r['parent'] for r in same}==set(parents),
                'missing same-condition branch')
        require(len({(r['off_state'],r['off_write'],r['scores']['off']['passed'])
                     for r in same})==1,'learning-off control drift')
    out={}
    for parent in parents:
        group=[r for r in rows if r['parent']==parent]
        require(len(group)==20,'unpaired development set')
        passed={k:np.array([r['scores'][k]['passed'] for r in group]) for k in ROLES}
        passed['prior']=np.array([r['previous_pass'] for r in group])
        result=passed['fitted']
        out[parent]={k:dict(passed=int(v.sum()),wins=int((result&~v).sum()),
                            losses=int((v&~result).sum())) for k,v in passed.items()}
        out[parent]['refit_effects']=sum(r['refit']['applied'] for r in group)
        out[parent]['duration_effects']=sum(r['duration']['applied'] for r in group)
        out[parent]['learned_effects']=sum(r['learned']['applied'] for r in group)
    return out


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__)
    cli.add_argument('folder',type=Path)
    args=cli.parse_args()
    folder=args.folder
    rows=audit(folder)
    (folder/'checks/repeat-public.json').write_text(json.dumps(rows,indent=1,allow_nan=False)+'\n')
    if folder.name==JOBS[-1]:
        report=summary(folder.parent)
        (folder.parent/'checks/repeat-public.json').write_text(json.dumps(report,indent=2)+'\n')
        print(report)
