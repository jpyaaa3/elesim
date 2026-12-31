"""Identify and render time-matched success and failure examples after scoring."""
from collections import defaultdict
from pathlib import Path
import argparse
import csv
import math
import subprocess
import sys

from .go2_compound_audit import fingerprint
from .go2_compound_transitions import write_table


def severity(d):
    def error(k):
        value=float(d[k])
        return abs(value-100.) if math.isfinite(value) else 0.
    tilt=max(float(d[k]) for k in ('roll','pitch'))
    return (d['task_pass']!='True',bool(d['fault']),max(0.,tilt-10),
            d['home']!='True',max(error(k) for k in ('rx','ry','rw')),tilt,d['name'])


def select(rows):
    groups=defaultdict(dict)
    for d in rows:
        if d['condition'] and d['group']!='R':
            key=d['diagnostic'] or d['path']
            groups[d['cohort'],d['condition']][key]=d
    result={}
    for split,tag,branch in [('old','compound','F'),('new','fresh','F'),
                             ('new','switch','T'),('old','arm','arm'),('blind','combined','X')]:
        needed={'D0','D2'} | (set() if split=='blind' else {'A'})
        choices=[]
        for (cohort,_),items in groups.items():
            if cohort!=split or not needed<=items.keys():
                continue
            c=items['D2']
            if (c['domain'] not in ('H2','X2') if branch=='arm' else c['group']!=branch):
                continue
            choices.append(items)
        if not choices:
            continue
        won=[g for g in choices if g['D2']['task_pass']=='True']
        gains=[g for g in won if g['D0']['task_pass']=='False']
        lateral=[g for g in gains if g['D2']['key'][:1] in 'AD']
        selected=[]
        if won:
            selected.append(('success',min(lateral or gains or won,key=lambda g:severity(g['D2']))))
        worst=max(choices,key=lambda g:severity(g['D2']))
        if not selected or selected[0][1] is not worst:
            selected.append(('worst',worst))
        for label,group in selected:
            # If the frozen controller was fixed, show the first prespecified
            # guided PPO seed as an illustration, never the best unseen run.
            names=(['D0','fixed' if 'fixed' in group else '1216111-guided','D2']
                   if split=='blind' else ['A','D0','D2'])
            result[f'{tag}-{label}']=[group[k] for k in names]
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('--render',action='store_true')
    p.add_argument('--only',nargs='*')
    args=p.parse_args()
    movie=args.root/'videos'
    movie.mkdir(exist_ok=True)
    with (args.root/'audit/trials.csv').open() as f:
        choices=select(csv.DictReader(f))
    records=[]
    for name,rows in choices.items():
        files=[args.root/'results'/(r['name']+'.npz') for r in rows]
        if not all(fingerprint(f)==r['sha256'] for f,r in zip(files,rows)):
            raise ValueError('Movie paths differ from scored runs')
        out=movie/(name+'.mp4')
        if args.render and (not args.only or name in args.only):
            subprocess.run([sys.executable,'-m','workbench.research.analysis.go2_compound_movie',
                            *map(str,files),'--out',str(out)],check=True)
        print(name,rows[-1]['name'],rows[-1]['task_pass'])
        for i,row in enumerate(rows):
            records.append(dict(movie=name,sha256_movie=fingerprint(out) if out.exists() else '',
                               panel=i,**row))
    write_table(movie/'index.csv',records)


if __name__=='__main__':
    main()
