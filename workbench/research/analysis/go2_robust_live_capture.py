"""Prepare the D100 trace tag or index the returned files. No host or device access."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .go2_robust_acceptance_registry import checked_path, fingerprint, read, require, verify_freeze
from ..experiments.go2_repair_pivot import EXPECTED
from ..experiments.go2_robust_pivot_overlay import SOURCES
from ..experiments.go2_robust_pivot_trials import check_tags


CASE = 'G-D100-installed'
OFF_CONFIG = 'fd450783ab4b377fab02952913f5234407f291deb3489127a0d88beb3d64573c'
# Output of go2_robust_pivot_overlay.build on its pinned installed Sim input.
RUNTIME = '30f703d0b042645478af9fe8e7b4e16bf924ee0d1565442016bdb773a953822a'
INPUTS = {'report':'out/task/report.json', 'telemetry':'out/task/telemetry.jsonl',
          'placement':'placement.yaml', 'evidence':'evidence.json'}


def tag(freeze, plan_hash, role):
    policy = freeze['policies'][role]
    value = dict(case_id=CASE, role=role, plan_hash=plan_hash, freeze=policy['id'],
                 policy_sha256=freeze['files'][policy['checkpoint']])
    check_tags(value)
    return value


def expected_sources(freeze, role):
    """Bind loaded names to the selected policy, not a digest from another study."""
    expected = {k:v for k,v in EXPECTED.items() if k!='snapshot.npz'}
    expected['runtime.py'] = RUNTIME
    if role=='off':
        expected['config.yaml'] = OFF_CONFIG
    for name in [*(m+'.py' for m in SOURCES),'pivot_015_short.npz']:
        hashes = {freeze['files'][path] for path in freeze['policies'][role]['files']
                  if Path(path).name==name}
        require(len(hashes)==1,'missing or ambiguous frozen live module '+name)
        value, = hashes
        require(expected.get(name,value)==value,'changed automatic pivot profile')
        expected[name] = value
    return expected


def placement(path, condition):
    """The workbench override reserves the same one device for both GPU services."""
    import yaml

    class Loader(yaml.SafeLoader):
        pass

    Loader.add_constructor('!override',Loader.construct_sequence)
    try:
        services = yaml.load(path.read_text(),Loader=Loader)['services']
    except yaml.YAMLError as exc:
        raise ValueError('invalid service placement') from exc
    for role in ('sim','pilot'):
        prefix = f"svc-{condition['system_id']}-{role}-readiness-"
        entries = [svc for name,svc in services.items() if name.startswith(prefix)]
        require(len(entries)==1,'missing or ambiguous service '+role)
        devices = entries[0]['deploy']['resources']['reservations']['devices']
        require(len(devices)==1 and devices[0]['driver']=='nvidia'
                and devices[0]['device_ids']==[condition['gpu_uuid']]
                and 'gpu' in devices[0]['capabilities'],'wrong GPU reservation '+role)


def collect(root, directory, evidence, sources, condition):
    """Read a single original run. More than one trace is an ambiguous boot."""
    traces = list((directory/'d100-walk').glob('trace-*.jsonl'))
    require(len(traces)==1,'expected one Sim motor trace')
    paths = {k:directory/v for k,v in INPUTS.items()}
    paths['trace'] = traces[0]
    index = {}
    for key, path in paths.items():
        name = path.relative_to(root).as_posix()
        require(not path.is_symlink() and path.is_file(),'missing live input '+name)
        index[key] = dict(path=name,sha256=fingerprint(path))
        checked_path(root,name,index[key]['sha256'])
    placement(paths['placement'],condition)
    require(read(paths['evidence'])==evidence,'mismatched mounted evidence')
    with paths['trace'].open() as stream:
        setup = json.loads(next(stream))['setup']
    validate(setup,evidence,sources,index['evidence']['sha256'])
    return index


def validate(setup, evidence, expected, evidence_sha):
    require(all(setup.get(k)==v for k,v in evidence.items()),'wrong D100 run tag')
    for key, value in dict(expected,**{'evidence.json':evidence_sha}).items():
        require(setup['sha'].get(key)==value,'unverified live input '+key)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('role',choices=('candidate','off'))
    cli.add_argument('--freeze-sha256',required=True)
    cli.add_argument('--plan-sha256',required=True)
    cli.add_argument('--collect',type=Path,help='Returned run directory under ROOT, relative to ROOT')
    args = cli.parse_args()
    root = args.root.resolve()
    freeze = verify_freeze(root,args.freeze_sha256)
    plan = read(checked_path(root,'acceptance/plan.json',args.plan_sha256))
    item, = [c for c in plan['cases'] if c['id']==CASE]
    require(item['split']=='G' and item['group']=='auto' and args.role in item['roles'],
            'unregistered D100 run')
    evidence = tag(freeze,args.plan_sha256,args.role)
    sources = expected_sources(freeze,args.role)
    result = evidence
    if args.collect is not None:
        require(not args.collect.is_absolute() and '..' not in args.collect.parts,
                'use a relative run directory')
        result = collect(root,root/args.collect,evidence,sources,item['condition'])
    print(json.dumps(result,sort_keys=True,allow_nan=False))


if __name__=='__main__':
    main()
