"""Assemble disjoint parallel actor/critic updates, then test first divergences."""
from argparse import ArgumentParser
from pathlib import Path
import json
import numpy as np

from .go2_robust_repeat_prefix import simulate, difference, parents, checked_path, fingerprint, read, require
from .go2_robust_repeat_public import matched_pair, SEEDS
from .go2_robust_refit_compare import records
from ..experiments import go2_robust_context as ctx

HEADS={'ur':(8,), 'zq':(3,4), 'zt':(5,)}


def combine(base,branches):
    require(base[2]==2 and set(branches)==set(HEADS),'missing parent or update')
    actor,value=[x.copy() for x in base[:2]]
    used=set()
    for key,keys in HEADS.items():
        a,b,v=branches[key]
        require(v==3 and not used.intersection(keys),'conflicting updates')
        used.update(keys)
        active=np.isin(np.arange(len(a))%len(ctx.DECISIONS),keys)
        for x,y,before in ((actor,a,base[0]),(value,b,base[1])):
            np.testing.assert_array_equal(y[~active],before[~active])
            require(y.shape==before.shape and np.isfinite(y).all(),'wrong model')
            x[active]=y[active]
    # All three children were independently trained from V2. The update
    # depth remains 3, and we account for every child in the cost ledger.
    return actor,value,3


def assemble(root,i,preview=False):
    index=f'{i:02d}'
    parent='xc'+index
    folder=root/('ur'+index)
    prior=read(root/parent/'checks/training.json')
    sha=prior['stats']['actor']
    base=ctx.load(checked_path(folder,'plans/initial.npz',sha),sha)
    weights={}
    meta=dict(parent=parent,parent_sha=sha,depth=3,additional_updates=3,
              physics_steps=prior['stats']['steps'],updates={})
    for key in HEADS:
        job=key+index
        path=root/job
        checked_path(path,'plans/initial.npz',sha)
        rel='results/'+prior['role']+'-v3.npz'
        if preview and key=='ur':
            require(i==1,'preview only covers verified first branch')
            early=read(folder/'checks/early-model.json')
            digest=early['actor']
            steps=early['steps']
        else:
            reg=read(path/'checks/training.json')
            require(reg['refit']['parent']==parent and reg['refit']['from_sha256']==sha and
                    reg['role']==prior['role'] and reg['stats']['actor']==reg['files'][job+'/'+rel],
                    'different seed, role, or initial policy')
            digest=reg['stats']['actor']
            steps=reg['refit']['steps']
        require(steps==76064,'wrong training budget')
        weights[key]=ctx.load(checked_path(path,rel,digest),digest)
        meta['physics_steps']+=steps
        meta['updates'][job]=digest
    merged=combine(base,weights)
    dest=folder/'checks/joint-v3.npz'
    digest=fingerprint(dest) if dest.exists() else ctx.save(dest,*merged)
    for x,y in zip(ctx.load(dest,digest),merged,strict=True):
        np.testing.assert_array_equal(x,y)
    meta['actor']=digest
    return dest,meta


def validate(root,pair):
    indices=(2*pair-1,2*pair)
    for key in HEADS:
        reports=[read(root/f'{key}{i:02d}/checks/training.json') for i in indices]
        require(matched_pair(*reports)==SEEDS[pair-1],'unmatched training inputs')
    return indices


def screening(root,i,preview=False):
    actor,meta=assemble(root,i,preview)
    job=f'ur{i:02d}'
    path=root/job
    ur=checked_path(path,'results/'+read(root/meta['parent']/'checks/training.json')['role']+'-v3.npz',
                    meta['updates'][job])
    zq='phase'+str((i+1)//2)
    report=read(root/'checks'/('replication-'+zq+'.json'))
    before=records(root,zq,report)
    out=[]
    for c,old,model,r in parents(root):
        if model.stem!=meta['parent']:
            continue
        require(c['split']=='development' and fingerprint(model)==meta['parent_sha'],'wrong exposure')
        key='vc11-'+c['name'].split('-')[1] if c['name'].startswith('xe') else c['condition']
        _,brake,score=before[key,'dr' if i%2 else 'nominal']
        n=c['n']
        with np.load(path/'src/home_gait/loaded_stand.npz') as s, np.load(old) as z, np.load(brake) as b:
            feet,raw,other=s['feet'],dict(z),dict(b)
        np.testing.assert_array_equal(raw['rows'][:n+1],other['rows'][:n+1])
        walk=simulate(raw,c,feet,ur)
        joint=simulate(raw,c,feet,actor)
        onset=difference(walk,joint)
        require(onset is None or onset>=n,'brake contaminated cruise')
        ref=simulate(other,c,feet,actor)
        out.append(dict(name=key,source=r['sha'],brake=fingerprint(brake),passed=r['passed'],
                        brake_passed=score['passed'],release=n,vs_parent=difference(raw,joint),
                        vs_ur=onset,vs_zq=difference(other,ref)))
    require(len(out)==20 and len({r['name'] for r in out})==20,'missing cases')
    (path/'checks/joint-prefix.json').write_text(json.dumps(dict(meta=meta,rows=out),indent=1)+'\n')
    print(job,meta,flush=True)
    for r in out:
        if not r['passed'] or not r['brake_passed']:
            print(r['name'],r['passed'],r['brake_passed'],r['vs_parent'],r['vs_ur'],r['vs_zq'])


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    mode=p.add_mutually_exclusive_group()
    mode.add_argument('--pair',type=int,choices=(1,2))
    mode.add_argument('--preview',action='store_true')
    a=p.parse_args()
    if a.preview:
        screening(a.root,1,True)
    else:
        for pair in ([a.pair] if a.pair else [1,2]):
            for i in validate(a.root,pair):
                screening(a.root,i)
