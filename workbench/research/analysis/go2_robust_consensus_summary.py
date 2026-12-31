"""Join independent development fits to the audited, identical zero-output trials."""
from argparse import ArgumentParser
from pathlib import Path
import json

from .go2_robust_public_replicate import compare
from .go2_robust_public_summary import score, summarize
from .go2_robust_stable_trials import read, require, checked_path, models, parents


def join(root, group, prefix):
    base = compare(root, group)
    start = 1 if group == 'aligned' else 5
    require(prefix == 'zc' or (prefix == 'zs' and start == 1), 'unavailable comparison')
    old = {x['name']: x['scores'] for x in base['rows']}
    rows = {key: dict(off=value['off']) for key, value in old.items()}
    changes = []
    for index in range(start, start+4):
        folder = root/f'{prefix}{index:02d}'
        actors = models(folder)
        inputs = {c['name']: r['sha'] for c, _, r in parents(folder)}
        cases = {x['name']: x for x in read(folder/'plans'/(folder.name+'.json'))}
        results = read(folder/'checks/stable.json')
        require(set(cases)=={x['name'] for x in results}, 'missing physical trial')
        for trial in results:
            name, job = trial['name'], trial['actor']
            case = cases[name]
            role = 'dr' if int(job[-1]) % 2 else 'nominal'
            key = 'vc11-'+name.split('-')[1] if index == start else case['condition']
            require(role not in rows[key] and case['robust']['sha256']==actors[job],
                    'duplicate or swapped actor')
            checked_path(folder,'plans/'+job+'.npz',actors[job])
            before, after = trial['before'], trial['after']
            checked_path(folder,'results/'+name+'.npz',after['sha'])
            require(before['passed']==old[key][role]['passed'] and
                    before['sha']==inputs[name],'unmatched baseline')
            rows[key][role] = score(after['passed'],dict(after['motion'],sha256=after['sha']))
            changes.append(dict(condition=key, role=role, effect=trial['effect'],
                                previous=before['passed'], current=after['passed']))
    result = [dict(name=key,scores=values) for key,values in rows.items()]
    return dict(group=group, mode=prefix, before=base['summary'], summary=summarize(result),
                changes=changes, rows=result)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('prefix',choices=('zs','zc'))
    args = cli.parse_args()
    for group in (('aligned','second') if args.prefix=='zc' else ('aligned',)):
        report = join(args.root,group,args.prefix)
        path = args.root/'checks'/f'{args.prefix}-{group}.json'
        path.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
        print(group, report['summary'])
