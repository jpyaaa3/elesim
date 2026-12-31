"""Run a registered D100 G restoration batch in a staged research process.

This suite exercises the automatic yaw and fallback branches of the policy
bundle. The bundle hash identifies the registration; the learned residual
actor is not invoked by these branches. Physical owners and source hashes are
recorded separately. Development runs use go2_robust_pivot.py instead.
"""
from __future__ import annotations

import argparse
from io import BytesIO
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np

if __package__:
    from .go2_robust_pivot import Trial,GROUPS
    from .go2_repair_pivot import EXPECTED
else:
    from go2_robust_pivot import Trial,GROUPS
    from go2_repair_pivot import EXPECTED


MEASURED='b17d576d02645f402ca8e955201b5b706dee09344537b1cb9607887671b88561'
ROLES=('candidate','handoff','reject','hold')


def check_tags(evidence):
    if (not isinstance(evidence,dict) or
            set(evidence)!={'case_id','role','freeze','plan_hash','policy_sha256'} or
            not all(isinstance(value,str) for value in evidence.values()) or
            not all(re.fullmatch('[0-9a-f]{64}',evidence[k]) for k in ('freeze','plan_hash','policy_sha256'))):
        raise ValueError('unbound experiment inputs')


def registered(case_id):
    prefix='G-pivot-'
    if not case_id.startswith(prefix):
        raise ValueError('expected registered D100 identifier')
    group,suffix=case_id[len(prefix):].split('-')
    if group=='k7157':
        if suffix not in ('0','1','2'):
            raise ValueError('unknown contact restoration')
        return 42,817,(1.,.97931,1.02445)[int(suffix)],MEASURED,('candidate','original')
    label={'control':'dev2','new1':'novel1','new2':'novel2'}.get(group)
    if label is None:
        raise ValueError('unknown clockwise study')
    motion,mu,seeds=GROUPS[label]
    if suffix not in {str(v) for v in seeds}:
        raise ValueError('unknown clockwise seed')
    roles=ROLES+('direct','gated','delayed') if group=='control' else ROLES
    return int(suffix),motion,mu,None,roles


def unpack(plan):
    names,jobs=set(),[]
    if not isinstance(plan,list) or not plan:
        raise ValueError('missing pivot plan')
    for item in plan:
        c=dict(item)
        pins=c.pop('evidence',None)
        check_tags(pins)
        ident,role=pins['case_id'],pins['role']
        seed,motion,mu,measured,roles=registered(ident)
        name=ident+'--'+role
        expected=dict(name=name,key='E',seed=seed,motion=motion,mu=mu,friction=.8*mu,
                      initial=c['initial'],initial_sha256=measured or EXPECTED['snapshot.npz'],
                      entry_digest=measured,original_route=role=='original',film=True,
                      path='repair' if role in ('candidate','original') else role)
        if c!=expected or role not in roles or name in names:
            raise ValueError('unregistered pivot condition, controller, or repeated trial')
        jobs.append((c,pins))
        names.add(name)
    if len({c['entry_digest'] for c,_ in jobs})!=1 or len({pins['plan_hash'] for _,pins in jobs})!=1:
        raise ValueError('one registered plan and entry pose per worker')
    return jobs


def stamp(path,case,pins,solver):
    """Append only identified metadata to the freshly closed trial archive."""
    check_tags(pins)
    spec=np.asarray([solver.samples,solver.iterations,solver.dt,solver.horizon])
    if not np.array_equal(spec,[4096,4,.02,12]):
        raise ValueError('changed MPPI specification')
    fields=dict(pins,case=json.dumps(case,sort_keys=True,allow_nan=False),
                solver_spec=spec,experiment='automatic_pivot')
    with ZipFile(path,'a') as archive:
        if {k+'.npy' for k in fields}.intersection(archive.namelist()):
            raise ValueError('duplicate raw metadata')
        for key,value in fields.items():
            buf=BytesIO()
            np.save(buf,np.asarray(value),allow_pickle=False)
            archive.writestr(key+'.npy',buf.getvalue())


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--plan',type=Path,required=True)
    cli.add_argument('--source',type=Path,default=Path('/trial/d100'))
    cli.add_argument('--out',type=Path,default=Path('/out'))
    args=cli.parse_args()
    jobs=unpack(json.loads(args.plan.read_text()))
    args.out.mkdir(exist_ok=True,parents=True)
    bench=Trial(args.source,jobs[0][0]['entry_digest'])
    for case,pins in jobs:
        target=args.out/(case['name']+'.npz')
        if target.exists():
            raise ValueError('registered result already exists')
        with TemporaryDirectory(dir=args.out,prefix='pivot-') as d:
            pending=Path(d)/target.name
            try:
                bench.run(case['path'],case['seed'],pending,SimpleNamespace(**case))
            finally:
                bench.fixed.restore()
            stamp(pending,case,pins,bench.impl)
            pending.rename(target)


if __name__=='__main__':
    main()
