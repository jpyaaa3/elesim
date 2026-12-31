"""Fit only the two observed actions and replay scoped outputs on existing public records."""
from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np

from ..experiments import go2_robust_scoped_placement as scope
from .go2_robust_acceptance_registry import checked_path, fingerprint, read, require
from .go2_robust_refit_compare import PARENT, TRAINING, records
from .go2_robust_refit_prefix import check_change, observed_outputs, RobustControl, replay


def fit(folder):
    ctx = scope.ctx
    report = read(folder/'checks/training.json')
    def source(rel):
        return checked_path(folder,rel,report['files'][folder.name+'/'+rel])
    plan = read(source('plans/'+folder.name+'.json'))
    old = ctx.load(folder/'plans/initial.npz',report['refit']['from_sha256'])
    new = ctx.load(folder/'results'/(report['role']+'-v3.npz'), report['stats']['actor'])
    require((old[2],new[2])==(2,3),'wrong update')
    batch = []
    for c in plan:
        rel = 'results/'+c['name']+'.credit.npz'
        if folder.name+'/'+rel not in report['files']:
            continue
        require(c['split']=='train' and (c['robust']['explore'],c['robust']['occurrence'])
                in ((3,0),(4,1)), 'different intervention')
        with np.load(source(rel),allow_pickle=False) as z:
            batch.append((c,dict(z)))
    before = [scope.expand(x) for x in old[:2]]
    model = folder/'checks/scoped-placement.npz'
    with scope.active():
        w,v,stats = ctx.improve(batch,*before)
        require(int(stats[:,0].sum())==len(report['refit']['effects']), 'missing pairs')
        for original, fitted, shared in zip(before,(w,v),new[:2],strict=True):
            expected = scope.expand(shared)
            expected[4::len(scope.DECISIONS)] = original[4::len(scope.DECISIONS)]
            np.testing.assert_allclose(fitted, expected, atol=1.e-11, rtol=0.)
        if not model.exists():
            ctx.save(model,w,v,3)
        sha = fingerprint(model)
        actor,critic,step = ctx.load(model,sha)
        require(step==3, 'wrong reload')
        for x,y in ((w,actor),(v,critic)):
            np.testing.assert_array_equal(x,y)
    return model, sha


def audit(root, group, branch):
    parent = PARENT[group]
    job = TRAINING[group][int(branch=='nominal')]
    folder = root/job
    model, sha = fit(folder)
    report = read(root/'checks'/('replication-'+parent+'.json'))
    raw = records(root,parent,report)
    rows = []
    for (name,label),(c,path,score) in sorted(raw.items()):
        if branch!=label:
            continue
        with np.load(path,allow_pickle=False) as z:
            data = dict(z)
        with np.load(path.parents[1]/'src/home_gait/loaded_stand.npz',allow_pickle=False) as stand:
            original = replay(data,c,folder/'plans/initial.npz',stand['feet'],return_estimate=True)
            with scope.active():
                control = RobustControl(dict(mode='context',path=str(model),sha256=sha),stand['feet'])
                result = observed_outputs(data,control,'context')
        tick = check_change(original,result,(3,4),c['n'])
        a,b = original['rl_options'],result['rl_options']
        changed = a[a[:,2]!=b[:,2]]
        require(all(o[1]==3 or o[-4]==.5 for o in changed),'spill into other placements')
        rows.append(dict(name=name, prior_pass=score['passed'], sha=fingerprint(path),
                         first_target=tick,first_decision=int(changed[0,1]) if len(changed) else None))
    require(len(rows)==20,'incomplete replay')
    result = dict(group=group,branch=branch,sha256=sha,rows=rows)
    (folder/'checks/scoped-prefix.json').write_text(json.dumps(result,indent=2)+'\n')
    return result


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('group',choices=('phase1','phase2'))
    args = parser.parse_args()
    for branch in ('dr','nominal'):
        report = audit(args.root,args.group,branch)
        print(branch,report['sha256'],sum(r['first_target'] is not None for r in report['rows']))
