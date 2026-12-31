"""Audit the union of naturally active and deliberately activated brake trials.

Off in this table means inactive *brake direction*, not the full policy ablation.
The forced cases are development diagnostics only and never selection results.
"""
from argparse import ArgumentParser
from pathlib import Path
import json
import numpy as np

from .go2_robust_brake_wrench_trials import sources,checked_path,read,require,fingerprint
from .go2_robust_acceptance_trials import stance_excursion
from .go2_robust_balance_response import response


def metrics(rows,n):
    brake=rows[n:]
    result=dict(ticks=len(brake)-1,peak_tilt=float(abs(brake[:,4:6]).max()))
    if len(brake)==221:
        angle=np.rad2deg(np.unwrap(np.deg2rad(brake[::48,6])))
        result.update(peak_mm=float(1000*np.linalg.norm(brake[:,1:3]-brake[0,1:3],axis=1).max()),
                      slip_mm=float(stance_excursion(brake).max()),
                      net_deg=float(abs(np.diff(angle)).max()))
    return result


def summary(rows):
    paired=[r for r in rows if 'peak_mm' in r['before'] and 'peak_mm' in r['after']]
    result=dict(count=len(rows),original=sum(r['original'] for r in rows),
                candidate=sum(r['candidate'] for r in rows),
                recovered=sum(not r['original'] and r['candidate'] for r in rows),
                lost=sum(r['original'] and not r['candidate'] for r in rows),
                both_complete=len(paired))
    for k in ('peak_mm','slip_mm','net_deg','peak_tilt'):
        diff=[r['after'][k]-r['before'][k] for r in paired]
        result[k]=dict(reduced=sum(d<0 for d in diff),increased=sum(d>0 for d in diff),
                       median_change=float(np.median(diff)) if paired else None)
    return result


def index(root,job,preview):
    folder=root/job
    rows=read(folder/'checks'/('wrench-preview.json' if preview else 'wrench.json'))
    by_name={r['name']:r for r in rows}
    require(len(by_name)==len(rows) and rows,'empty or duplicate case')
    return by_name


def audit(root,preview):
    rows=[]
    for i in range(1,5):
        uw,ug=f'uw0{i}',f'ug0{i}'
        current=index(root,uw,preview)
        alternate=index(root,ug,preview) if i!=3 else {}
        require(set(alternate)=={k for k,v in current.items() if v['first'] is None},
                'probe must cover the exact inactive complement')
        for case,path,hist in sources(root,uw):
            name=case['name']
            n=case['n']
            natural=current.pop(name)
            forced=alternate.pop(name,None)
            changed=forced or natural
            require(changed['first'] is not None and changed['source']==natural['source']==hist['sha']
                    and changed['passed_before']==natural['passed_before']==hist['passed'],'wrong source')
            j=ug if forced else uw
            with np.load(path) as src:
                a=dict(src)
            choice=a['rl_options']
            brake=choice[choice[:,1]==3]
            require(len(brake)==1 and brake[0,2]==int(forced is None),'unexpected learned choice')
            row=dict(job=j,name=name,source=hist['sha'],key=case['key'],probe=bool(forced),
                     actor=hist['actor'],gap=float(brake[0,3]),first=changed['first']-n,
                     original=hist['passed'],original_violations=hist['violations'],
                     before=metrics(a['rows'],n))
            if not preview:
                if forced:
                    require(natural['after']['passed']==hist['passed'] and
                            natural['effect']['first_write'] is None,'inactive control diverged')
                result=checked_path(root/j,'results/'+name+'.npz',changed['after']['sha'])
                with np.load(result) as z:
                    b=dict(z)
                require(changed['effect']['next_tick'] and changed['effect']['load_changed']
                        and changed['probe']==bool(forced),'unchanged or mislabeled intervention')
                row.update(actor_output=changed['after']['sha'],candidate=changed['after']['passed'],
                           after=metrics(b['rows'],n),contact=response(a,b,n),
                           candidate_violations=changed['after']['motion']['violations'])
            rows.append(row)
        require(not current and not alternate,'foreign experiment')
    require(len(rows)==len({r['source'] for r in rows})==80,'incomplete public sources')
    groups={key:[r for r in rows if r['probe']==forced] for key,forced in (('natural',False),('forced',True))}
    result={k:dict(count=len(v),original=sum(r['original'] for r in v)) if preview else summary(v)
            for k,v in groups.items()}
    return dict(summary=result,rows=rows)


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('--preview',action='store_true')
    a=parser.parse_args()
    report=audit(a.root,a.preview)
    dst=a.root/'checks'/('brake-contrast-inputs.json' if a.preview else 'brake-contrast.json')
    dst.write_text(json.dumps(report,indent=1,allow_nan=False)+'\n')
    print(report['summary'])
