"""Build the pre-registered final single-scene tasks. Never run the simulator here."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import chain, zip_longest
import json
from pathlib import Path

from .go2_compound_domains import domain_cases
from .go2_compound_matrix import KEYS, holdout, reversals, save, transitions, variable
from .go2_compound_regression import regression_cases


def digest(file):
    return sha256(file.read_bytes()).hexdigest()


def round_robin(*groups):
    for parts in zip_longest(*groups):
        yield from (c for c in parts if c is not None)


def registry(root, candidate, checkpoint=None):
    if candidate not in ('C','D0','D1','B') or (candidate=='D1') != bool(checkpoint):
        raise ValueError('unknown candidate or missing weights')
    gains={c['key'][0]:c['scales'] for c in json.loads((root/'src/d0.json').read_text())}

    def configure(c,group,film=False):
        r={**c,'group':group,'film':film}
        if c['path']==candidate and not c.get('r_home'):
            if candidate!='B':
                r['finish']=True
            if candidate=='D0':
                r['scales']=gains.get(c['key'][0],[1.,1.,1.])
            if candidate=='D1':
                r['checkpoint']=checkpoint
        return r

    paths=list(dict.fromkeys(['A','B',candidate]))
    F=[configure(c,'F',True) for c in holdout(paths)]
    # Keep the three measurements adjacent and rotate who runs first.
    groups={'F':F, 'start':[configure(dict(name=f'boot-{candidate}-{k}',key=k,path=candidate),'boot')
                            for k in KEYS]}
    rhome=regression_cases('RHome','full')
    rtrial=regression_cases(candidate,'full')
    r=defaultdict(list)
    for a,b in zip(rhome,rtrial,strict=True):
        r[(a['key'],a['r_group'],bool(a.get('walk20')))].append((configure(a,'R'),configure(b,'R')))
    # A single identical command pair stays in the same process.
    rpairs=list(round_robin(*r.values()))
    groups['R']=[x for pair in rpairs for x in pair]
    if len(rpairs)!=287:
        raise ValueError('unexpected historical manifest')
    scheduled=[]
    for path in [candidate,'A']:
        for kind,items in [('V',variable(path)),('T',transitions(path)),('flip',reversals(path))]:
            for c in items:
                if path=='A' and (c['name'].startswith('V1-') or
                                   (kind=='T' and not c['name'].startswith('T00'))):
                    continue
                scheduled.append(configure(c,kind))
        for c in domain_cases(path,'final'):
            if path=='A' and c['domain'] not in ('H2','P1','X2'):
                continue
            scheduled.append(configure(c,c['domain'][0]))
    groups['controls']=[c for c in scheduled if c['path']=='A']
    groups['T']=[c for c in scheduled if c['group']=='T' and c['path']==candidate]
    for kind in ('H3','H4'):
        groups[kind]=[c for c in scheduled if c.get('domain')==kind]
    groups['other']=[c for c in scheduled if c['path']==candidate and c['group']!='T'
                     and c.get('domain') not in ('H3','H4')]
    names=list(chain.from_iterable(groups.values()))
    counts=Counter(c['group'] for c in names if c['path']==candidate)
    if counts!=dict(F=40,R=287,boot=8,T=384,flip=8,H=32,P=48,X=16,V=24):
        raise ValueError(counts)
    if len(groups['controls'])!=64 or len({c['name'] for c in names})!=len(names):
        raise ValueError('coverage or duplicate names')
    return groups


def queues(groups):
    # Run F alone for costs. Split the independent single-process trials by
    # total expected ticks. Every R pair runs in one scene with separate resets.
    lanes=[[],[]]
    # The first lane opens after the mass variants and the second after the
    # slower MPPI references. Charge those jobs before balancing trial counts.
    ticks=[sum(c.get('n',350)+400 for key in ('H3','H4') for c in groups[key]),
           sum(c.get('n',350)+400 for c in groups['controls'])]
    r=groups['R']
    trials=round_robin([r[i:i+2] for i in range(0,len(r),2)],
                       [[row] for row in groups['T']], [[row] for row in groups['other']])
    for items in trials:
        i=0 if ticks[0]<=ticks[1] else 1
        lanes[i].extend(items)
        ticks[i]+=sum(c.get('n',350)+c.get('tail',220)+180+c.get('wait',0)*2 for c in items)
    return {'first':[c for c in groups['F'] if c['name'].startswith('F1-')],
            'remaining':[c for c in groups['F'] if not c['name'].startswith('F1-')],
            **{k:groups[k] for k in ('start','controls','H3','H4')},
            'lane1':lanes[0], 'lane2':lanes[1]}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('candidate')
    parser.add_argument('--checkpoint')
    parser.add_argument('--seal',action='store_true')
    args=parser.parse_args()
    root=args.root
    plans=queues(registry(root,args.candidate,args.checkpoint))
    dest=root/('sealed' if args.seal else 'draft')
    dest.mkdir(exist_ok=not args.seal)
    ordered=list(chain.from_iterable(plans.values()))
    save(dest/'plan.json',ordered)
    for name,cases in plans.items():
        save(dest/f'{name}.json',cases)
    files=[f for f in (root/'src').rglob('*') if f.is_file() and f.suffix in ('.py','.npz','.pt')]
    files.extend([root/'run.sh',root/'src/d0.json',root/'execute.sh',*dest.glob('*.json')])
    if args.checkpoint:
        files.append(root/'results'/Path(args.checkpoint).relative_to('/out'))
    hashes={str(f.relative_to(root)):digest(f) for f in sorted(files) if f.name!='freeze.json'}
    code=sha256(json.dumps(hashes,sort_keys=True).encode()).hexdigest()
    manifest=dict(id=code,path=args.candidate,weights=args.checkpoint,files=hashes,
                  boot=['start','H3','H4','lane1','lane2'],counts={k:len(v) for k,v in plans.items()})
    (dest/'freeze.json').write_text(json.dumps(manifest,indent=2))
    (dest/'checks.sha256').write_text(''.join(f'{value}  {name}\n' for name,value in hashes.items()))
    print(code,len(ordered),manifest['counts'])


if __name__=='__main__':
    main()
