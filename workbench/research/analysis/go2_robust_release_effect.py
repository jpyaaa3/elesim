"""Disentangle pre-release drift, shifted interventions and fixed-world stops."""
from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path

from .go2_robust_acceptance_registry import read, require, checked_path


def classify(exposure, early, late):
    require(early['seed']==late['seed'] and early['key']==late['key']==exposure['command']
            and early['split']==late['split']=='train' and
            [early['n'],late['n']]==exposure['stops'], 'unmatched release pair')
    if not exposure['identical']:
        return 'approach_changed'
    if early['environment_hash']!=late['environment_hash']:
        return 'schedule_changed'
    return 'fixed_world'


def compare(plan, exposures, credits):
    pairs={x['pair']:x for x in credits}
    require(len(exposures)==32 and len(pairs)==len(credits)==64,'missing paired trials')
    counts=Counter()
    changes=[]
    for i,exposure in enumerate(exposures):
        a,b,c,d=plan[4*i:4*i+4]
        group=classify(exposure,a,c)
        counts[group]+=1
        x,y=[pairs.pop(h['robust']['noise']) for h in (a,c)]
        for pair,one,two in ((x,a,b),(y,c,d)):
            require({pair[k]['name'] for k in ('off','on')}=={one['name'],two['name']}
                    and pair['cmd']==one['key'] and all(pair[k]['release']==one['n']
                    for k in ('off','on')), 'credit mismatch')
        flips=[k for k in ('off','on') if x[k]['passed']!=y[k]['passed']]
        if flips:
            counts[group+'_flips']+=1
            changes.append(dict(group=group,index=i,command=x['cmd'],action=x['action'],
                                stops=exposure['stops'],flips=flips,opposite=exposure['decision'],
                                reasons={k:[z[k]['reason'] for z in (x,y)] for k in ('off','on')}))
    return dict(counts=counts,changes=changes)


def audit(folder):
    job=folder.name
    require(job in ('zq01','zq02','zq03','zq04'),'public training only')
    checks=folder/'checks'
    if (checks/'veto-credit.json').exists() and (checks/'phase-exposure.json').exists():
        reg=read(checks/'training.json')
        exposures=read(checks/'phase-exposure.json')['rows']
        credits=read(checks/'veto-credit.json')['rows']
    else:
        require(job=='zq03','no paired replay')
        reg=read(checks/'single-phase-diagnostic.json')['result']
        exposures=read(checks/'single-exposure.json')
        credits=read(checks/'single-credit.json')
    path='plans/'+job+'.json'
    plan=read(checked_path(folder,path,reg['files'][job+'/'+path]))
    return compare(plan,exposures,credits)


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('folders',nargs='+',type=Path)
    for folder in parser.parse_args().folders:
        result=audit(folder)
        (folder/'checks/release-effect.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
        print(folder.name,result['counts'])
