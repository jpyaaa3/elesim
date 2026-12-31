"""Attribute DE release and first landing changes to paired training draws."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from .go2_robust_phase_generalization import observations, fit_examples, head, read, checked_path, require


def de_inputs(root):
    case, = [r for r in read(root/'ur01/checks/joint-prefix.json')['rows'] if r['name']=='vc11-3']
    require(case['passed'] and not case['brake_passed'] and case['vs_zq'] is None, 'unexpected comparison')
    with np.load(checked_path(root,'xe01/results/xe01-3-xc01.npz',case['source'])) as a, \
            np.load(checked_path(root,'zv01/results/zv01-3-zq01.npz',case['brake'])) as b:
        release=case['release']
        first=release+1
        for field,start,idx in [('robust_targets',38,first),('rows',0,first+1)]:
            change=np.flatnonzero(np.any(a[field][:,start:]!=b[field][:,start:],axis=1))
            require(change[0]==idx, 'unexpected first difference')
        for ch,t in ((3,first),(4,release+31)):
            old,new=[s['rl_options'][s['rl_options'][:,1]==ch][0] for s in (a,b)]
            require(old[0]==new[0]==t and old[2]!=new[2], 'unexpected action')
            if ch==3:
                np.testing.assert_array_equal(old[7:],new[7:])
            yield head(ch,new[7:]),new[7:],new[3],old[3] if ch==3 else None


def attribute(data,labels,prior,critic,fitted,h,x):
    pairs=[(d,m) for d,m in zip(data,labels,strict=True) if d[1]==h]
    X=np.stack([d[2] for d,_ in pairs])
    y=np.array([d[3] for d,_ in pairs])
    gram=X.T@X+.5*np.eye(X.shape[1])
    weights=X@np.linalg.solve(gram,x)
    contributions=weights*(y-X@prior[h])
    old=prior[h]@x
    new=fitted[h]@x
    np.testing.assert_allclose(old+contributions.sum(),new,atol=1e-11,rtol=0.)
    def omit(excluded):
        rows=[[] for _ in prior]
        for j,((_,_,features,gain,mean),_) in enumerate(pairs):
            if j not in excluded:
                rows[h].append((features,gain,mean))
        return fit_examples(rows,prior,critic)[0][h]@x
    held={g:omit({i for i,(d,_) in enumerate(pairs) if d[0]==g}) for g in {d[0] for d,_ in pairs}}
    print(f'head {h} old {old:+.8f} new {new:+.8f} group-outs', {g:round(float(v),6) for g,v in held.items()})
    for i,((group,_,_,gain,_),m) in enumerate(pairs):
        name=m['on']['name'].split('-')[-2]
        print(name,m['cmd'],group,int(m['on']['passed']),int(m['off']['passed']),
              *(f'{f:+.6f}' for f in (gain,X[i]@prior[h],weights[i],contributions[i],omit({i}),held[group])))
    for label,predicate in (
        ('omit-both-failed', lambda m:not (m['on']['passed'] or m['off']['passed'])),
        ('omit-AQ',lambda m:m['cmd']=='AQ'),
        ('omit-DE',lambda m:m['cmd']=='DE'),
        ('only-different-outcomes',lambda m:m['on']['passed']==m['off']['passed']),
    ):
        exclude={i for i,(_,m) in enumerate(pairs) if predicate(m)}
        print(label,len(exclude),f'{old if len(exclude)==len(pairs) else omit(exclude):+.6f}')
    return old,new


def run(root):
    features=list(de_inputs(root))
    for i in range(1,5):
        folder=root/f'zq0{i}'
        data,labels,prior,critic,fitted,_=observations(folder)
        print(folder.name,'pair cmd group on off gain prior weight contribution omit-one omit-group')
        for h,x,expected,baseline in features:
            old,new=attribute(data,labels,prior,critic,fitted,h,x)
            if i==1:
                np.testing.assert_allclose(new,expected,atol=1e-11,rtol=0.)
                if baseline is not None:
                    np.testing.assert_allclose(old,baseline,atol=1e-11,rtol=0.)


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    run(parser.parse_args().root)
