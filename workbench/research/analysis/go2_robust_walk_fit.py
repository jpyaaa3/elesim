"""Training-only cross-seed attribution for all five walking choices of XC."""
from argparse import ArgumentParser
from pathlib import Path
from collections import defaultdict
import json
import numpy as np

from .go2_robust_timing_fit import solve
from .go2_robust_acceptance_registry import read,checked_path,require,fingerprint
from .go2_robust_compare import matched_pair
from ..experiments.go2_robust_phase_pair import PINS
from ..experiments.go2_robust_context import head,DECISIONS,matched,fit_examples,load
from ..experiments.go2_repair_reward import speeds,command_score


def inputs(folder):
    job=folder.name
    reg=read(checked_path(folder,'checks/training.json',PINS[job]))
    def file(rel):
        return checked_path(folder,rel,reg['files'][job+'/'+rel])
    plan={c['name']:c for c in read(file('plans/'+job+'.json'))}
    scores={x['noise']:x for x in read(folder/'checks/short-response.json')['rows']}
    initial=file('plans/initial.npz')
    actor=file('results/'+reg['role']+'-v1.npz')
    w,v,version=load(initial,fingerprint(initial))
    learned,critic,after=load(actor,fingerprint(actor))
    require(version==0 and after==1 and not w.any(),'different initial walk policy')
    groups=defaultdict(list)
    for t in reg['trials']:
        if not t['used'] or t['block']!=0:
            continue
        case=plan[t['case']]
        require(t['channel']<3 and case['split']=='train' and not t['budget_cut'],'not training')
        with np.load(file('results/'+case['name']+'.credit.npz')) as z:
            sample=dict(z)
        groups[case['robust']['noise']].append((case,sample,t))
    rows=[]
    examples=[[] for _ in w]
    for noise,pair in groups.items():
        effects=[]
        ex,reasons=matched([(c,d) for c,d,_ in pair],effects=effects)
        require(len(pair)==2 and len(effects)==1 and not any(reasons),'not matched')
        pair.sort(key=lambda t:t[1]['options'][int(t[1]['experiment'][0]),2])
        x=pair[0][1]
        o=x['options'][int(x['experiment'][0])]
        h=head(int(o[1]),o[7:])
        features,gain,value=ex[h][0]
        examples[h].append((features,gain,value))
        score=scores[noise]
        k=effects[0]['motor']
        require(k==score['start'] and gain==score['gap'],'wrong executed intervention')
        r=dict(noise=noise,head=h,channel=DECISIONS[h%len(DECISIONS)],x=features,
               command=score['key'],total=gain,walk=score.get('walk'),stop=score.get('brake'))
        for key,(c,d,t) in zip(('off','on'),pair,strict=True):
            n=c['n']
            with np.load(file('results/'+c['name']+'.npz')) as z:
                a=z['rows']
            require(n>=350 and len(a)>n and np.all(a[:n,56:59]==c['cmd']),'incomplete walk')
            velocity=speeds(a)
            immediate=command_score(velocity[k:min(n,k+20)],c['cmd'])
            if score['window']:
                np.testing.assert_allclose(immediate,score[key]['tracking'],atol=1.e-12,rtol=0)
            r[key]=dict(passed=bool(score[key+'_pass'] and not t['issues']),
                        immediate=float(immediate),steady=float(command_score(velocity[150:350],c['cmd'])))
        for key in ('immediate','steady'):
            r[key]=r['on'][key]-r['off'][key]
        rows.append(r)
    require(len(rows)==len(scores)==80,'incomplete training split')
    for a,b in zip(fit_examples(examples,w,v)[:2],(learned,critic),strict=True):
        np.testing.assert_allclose(a,b,rtol=0.,atol=1.e-9)
    return reg,rows,dict(initial=w,recorded=learned)


def refit(rows,initial,objective):
    w=initial.copy()
    for h in {x['head'] for x in rows}:
        subset=[x for x in rows if x['head']==h]
        w[h]=solve([x['x'] for x in subset],[x[objective] for x in subset],
                   [[x['off']['passed'],x['on']['passed']] for x in subset],initial[h])
    return w


def evaluate(rows,models):
    result={}
    for name,w in models.items():
        wins=losses=changed=passing=0
        for r in rows:
            pick=lambda a: 'on' if a[r['head']]@r['x']>0 else 'off'
            original,current=pick(models['recorded']),pick(w)
            before,after=r[original]['passed'],r[current]['passed']
            changed+=int(current!=original)
            wins+=int(after and not before)
            losses+=int(before and not after)
            passing+=int(after)
        result[name]=dict(count=len(rows),changed=changed,wins=wins,losses=losses,passing=passing)
    return result


def audit(root):
    data=[inputs(root/f'xc0{i}') for i in range(1,5)]
    require(matched_pair(data[0][0],data[1][0])!=matched_pair(data[2][0],data[3][0]),'unpaired seeds')
    result={}
    for i,(reg,rows,models) in enumerate(data):
        target=data[(i+2)%4][1]
        require({r['noise'] for r in rows}.isdisjoint(r['noise'] for r in target),'shared train draws')
        for objective in ('immediate','steady','walk'):
            models[objective]=refit(rows,models['initial'],objective)
        by_head={}
        for channel in sorted({r['channel'] for r in rows}):
            x=[r for r in rows if r['channel']==channel]
            by_head[channel]=dict(reversed=sum(bool(r['total']*r['walk']<0) for r in x),
                dominated=sum(bool(abs(r['stop'])>abs(r['walk'])) for r in x),
                pass_changes=sum(r['off']['passed']!=r['on']['passed'] for r in x),
                transfer=evaluate([r for r in target if r['channel']==channel],models))
        result[reg['role']]=dict(by_head=by_head,transfer=evaluate(target,models))
    return result


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    root=parser.parse_args().root
    result=audit(root)
    (root/'checks/walk-credit-transfer.json').write_text(json.dumps(result,indent=1,allow_nan=False)+'\n')
    for role,d in result.items():
        print(role,{k:(v['passing'],v['wins'],v['losses']) for k,v in d['transfer'].items()})
