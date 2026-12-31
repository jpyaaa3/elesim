"""Apply the fixed early warning model to disjoint settlement exploration pairs."""
import argparse
import json
from pathlib import Path

import numpy as np

from .go2_robust_early_risk import features, predict, ranking, checked_path, require, read

PIN='6fb571182a51f004c85ed83775293b3cffb719435d513c194162abc2f2cc61e7'


def single(z, r, motor):
    c=json.loads(str(z['case']))
    n=c['n']
    t=n+12+n%2
    require(c['split']=='train' and c['name']==r['name'] and n==r['release']
            and t<motor and z['robust_phase'][t]=='decel','incorrect warning time')
    require(r['passed'] or r['violation']>t,'post-failure signal')
    return features(z['robust_feedback'],z['rl_clock'],t)


def summarize(rows):
    n=len(rows)
    pos=[r for r in rows if r['alert']]
    out=dict(pairs=n, alerts=len(pos))
    for field in ['off_failed','on_failed','either_failed']:
        y=np.array([r[field] for r in rows],dtype=bool)
        count=int(y.sum())
        tp=sum(r[field] for r in pos)
        out[field]=dict(failures=count,detected=tp,false_alarm=len(pos)-tp,
                        missed=count-tp,auc=ranking(np.array([r['score'] for r in rows]),y)['auc']
                        if 0<count<n else None)
    return out


def excluded(folder,reg,model):
    """Preserve early faults without awarding a counterfactual intervention."""
    out=[]
    for item in reg['trials']:
        if item['block']!=2 or item['used']:
            continue
        rel='results/'+item['case']+'.npz'
        with np.load(checked_path(folder,rel,reg['files'][folder.name+'/'+rel]),allow_pickle=False) as z:
            c=json.loads(str(z['case']))
            n=c['n']
            t=n+12+n%2
            require(c['name']==item['case'] and c['split']=='train' and c['robust']['explore']==5,
                    'wrong discarded trace')
            record=dict(job=folder.name,name=c['name'],pair=c['robust']['noise'],key=c['key'],
                        fault=str(z['fault']),reason=item['discard_reason'],budget_cut=item['budget_cut'],
                        steps=item['steps'],alert=None)
            if t<len(z['robust_phase']) and z['robust_phase'][t]=='decel':
                signal=features(z['robust_feedback'],z['rl_clock'],t)
                value=float(predict(model['model'],signal))
                record.update(score=value,alert=value>=model['threshold'])
            out.append(record)
    return out


def audit(root,jobs,*,single_report=False):
    model=read(checked_path(root,'checks/early-risk-model.json',PIN))
    rows=[]
    discarded=[]
    for job in jobs:
        require(job in ('zt01','zt02','zt03','zt04'),'wrong job')
        folder=root/job
        if single_report:
            record=read(folder/'checks/single-settlement.json')
            require(record['unpaired'] and job in ('zt01','zt03'),'wrong partial report')
            reg,pairs=record['result'],record['details']['rows']
        else:
            reg=read(folder/'checks/training.json')
            pairs=read(folder/'checks/settlement.json')['rows']
        discarded.extend(excluded(folder,reg,model))
        effects={e['pair']:e for e in reg['refit']['effects']}
        for pair in pairs:
            e=effects.pop(pair['pair'])
            require(e['target']==pair['action']=='settle' and pair['motor']==e['motor'],
                    'unexpected intervention')
            vectors=[]
            for side in ('off','on'):
                r=pair[side]
                rel='results/'+r['name']+'.npz'
                with np.load(checked_path(folder,rel,reg['files'][job+'/'+rel]),allow_pickle=False) as z:
                    vectors.append(single(z,r,e['motor']))
            np.testing.assert_array_equal(*vectors)
            score=float(predict(model['model'],vectors[0]))
            a,b=not pair['off']['passed'],not pair['on']['passed']
            rows.append(dict(job=job,pair=e['pair'],cmd=pair['cmd'],score=score,
                             alert=score>=model['threshold'],off_failed=a,on_failed=b,either_failed=a or b))
        require(not effects and len(pairs)>0,'missing pairs')
    return dict(pin=PIN,unpaired=single_report,excluded=discarded,total=summarize(rows),by_job={j:summarize([r for r in rows if r['job']==j])
                for j in jobs},rows=rows)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('jobs',nargs='+')
    parser.add_argument('--single-report',action='store_true')
    args=parser.parse_args()
    print(json.dumps(audit(args.root,args.jobs,single_report=args.single_report),indent=2,allow_nan=False))
