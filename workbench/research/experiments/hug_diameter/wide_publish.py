"""Package planned paths with paired fixed and free replay evidence.

The catalogue audits a frozen generator. No search through alternative
methods takes place during publication, even for a failed lane.
"""
from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path
import json
import shutil

import numpy as np

from . import geometry as g
from .wide_design import strategy
from .wide_core import Planner
from .wide_library import REFERENCE_FILES, SCHEMA, load_layer_commands, reference_info, WideLibrary
from .wide_measurements import metrics
from .wide_geometry import digest, read, save
from .library import command_hash


def mode(row):
    return 'fixed' if not row['free'] else ('planted' if row['planted'] else 'unassisted')


def result(row):
    return dict(mode=mode(row), **{k:row[k] for k in (
        'key','lane','reason','success','accepted','would_abort','grasp','lift','hold_s','slip_mm',
        'contact_fraction','duration_s','body_stop_tick','peak_translation_mm','peak_rotation_deg',
        'peak_drift_mm','capture','initial_overlap','tick','grasp_tick','lift_tick','hold_start_tick','fault_links')})


def identity(r):
    return tuple([r['estimated_diameter_mm'],*r['measured_xy_mm']])


def compact(r):
    return dict(mode=mode(r),capture=r['capture'],initial_overlap=r['initial_overlap'], **{k:r[k] for k in ('radius','direction','dx','dy','dD','key','lane','accepted','reason','would_abort')})


def prepare_base(prior, directory):
    dst = directory/'reference'
    index = dict(schema=SCHEMA,solver_profile=digest(g.POLICY/'manifest.json'),
                 model_sha256=g.MANIFEST['required_physics']['model_sha256'],
                 reference={},layers={},reports={},simulation_only=True,dt_s=.01,seed=71,
                 units='centre and diameter mm; total q degrees; commands m, rad, rad/node, rad/node')
    for item in REFERENCE_FILES:
        dest=dst/item
        dest.parent.mkdir(parents=True,exist_ok=True)
        if not dest.exists():
            shutil.copyfile(prior/item,dest)
        if digest(prior/item)!=digest(dest):
            raise ValueError('Reference mismatch')
        index['reference'][item]=digest(dest)
    return index


def layer(root,dataset,key,d,planner,measurements,probes,split,main):
    base=[p for p in measurements if p['key']==key and p['method']=='wide' and p['split']==split]
    if not base or len({identity(r) for r in base}) != len(base):
        raise ValueError(f'Missing or duplicate primary estimates in {key}')
    if split in ('nominal','boundary') and (sorted(p['point'] for p in base)!=list(range(1,46))
                                           or any(r['rank'] for r in base)):
        raise ValueError(f'Missing original positions in {key}')
    if split=='boundary' and (d not in range(51, 250) or d%5 == 0):
        raise ValueError('Boundary runs cannot replace the primary grid')
    with np.load(root/'in'/f'{key}.npz',allow_pickle=False) as z:
        paths=z['commands'][[p['lane'] for p in base]]
    rows=[]
    for r,path in zip(base,paths,strict=True):
        uid = identity(r)
        pair = main[uid]
        if set(pair)!=set(('fixed','planted')) or any(
                p[k]!=r[k] for p in pair.values()
                for k in ('commands_sha256','point','rank','split','xy_mm','q_deg','feature','root')):
            raise ValueError(f'Unpaired nominal {uid}')
        evidence={k:result(v) for k,v in pair.items()}
        estimates=probes[uid]
        if any(r[k] != t[k] for t in estimates
               for k in ('commands_sha256','point','rank','q_deg','feature','root')):
            raise ValueError('Perturbed path or target changed at fixed estimate')
        contact=dict(q_deg=r['q_deg'],xy_mm=r['xy_mm'],feature=r['feature'],root=r['root'])
        family=strategy(d)
        if family!=r['family']:
            raise ValueError('Policy changed after run')
        regen=planner.methods(d,contact,r['weights'],family)[family]
        if not np.array_equal(regen,path) or command_hash(path)!=r['commands_sha256']:
            raise ValueError(f'Action mismatch {key} point {r["point"]}')
        support=reference_info(planner,d,contact,np.asarray(r['weights']),path)
        verified=all(e['capture'] for e in pair.values())
        reason=next((m+'_'+('body_stop' if e['would_abort'] else 'initial_overlap' if e['initial_overlap'] else e['reason'])
                     for m,e in evidence.items() if not e['capture']),'verified')
        rows.append(dict(contact,commands_sha256=r['commands_sha256'],point=r['point'],rank=r['rank'],
                         evidence=evidence,verified=verified,reason=reason,provenance=support,
                         probes=[compact(t) for t in estimates]))
    dst=dataset/f'd{d:g}.json'
    binary=dst.with_suffix('.npz')
    if binary.exists() and not np.array_equal(load_layer_commands(binary, d, rows), paths):
        raise ValueError('Conflicting bundle')
    save(dst,dict(diameter_mm=d,split=split,rows=rows))
    if not binary.exists():
        np.savez_compressed(binary,commands=paths,xy_mm=np.array([r['xy_mm'] for r in rows]),
                            verified=np.array([r['verified'] for r in rows]),diameter_mm=d)
    n=sum(r['verified'] for r in rows)
    return dict(meta_sha256=digest(dst),npz_sha256=digest(binary),requested=len(rows),verified=n,
                status='all_samples' if n==len(rows) else ('partial' if n else 'no_joint_pass'),split=split)


def publish(prior,root,directory,keys,*,partial=False):
    index=prepare_base(prior,directory)
    planner=Planner(directory/'reference')
    measurements=[]
    by_key=defaultdict(list)
    probes=defaultdict(list)
    main=defaultdict(dict)
    requests={}
    for key in keys:
        if key in index['reports']:
            raise ValueError('Duplicate replay')
        file=root/'out'/f'{key}.json'
        entries=list(metrics(root,key))
        index['reports'][key]=dict(report=digest(file),batch=read(file)['input_sha256'])
        for r in entries:
            measurements.append(r)
            by_key[key].append(r)
            if r['method']!='wide' or r['split'] not in ('nominal','boundary','blind','tolerance') or mode(r)=='unassisted':
                continue
            if r['success'] is None:
                raise ValueError(f'Unexecuted lane {key} {r["point"]}')
            uid=identity(r)
            probes[uid].append(r)
            if r['split']=='tolerance':
                continue
            if mode(r) in main[uid]:
                raise ValueError('Nonunique nominal estimate')
            main[uid][mode(r)]=r
            if mode(r)=='fixed':
                d=r['diameter_mm']
                if requests.setdefault(d,(key,r['split']))!=(key,r['split']):
                    raise ValueError('Conflicting layer')
    if not partial and {d for d, (_, split) in requests.items() if split=='nominal'} != set(range(50,251,5)):
        raise ValueError('Need a complete primary grid')
    if any(set(pair) != {'fixed','planted'} for pair in main.values()):
        raise ValueError('Unpaired fixed or planted input')
    for d,(key,split) in sorted(requests.items()):
        index['layers'][f'{d:g}']=layer(root,directory,key,d,planner,by_key[key],probes,split,main)
    # Preserve all the signed tests whose estimate did not have a nominal
    # replay. These cannot grant a verified-only lookup.
    supplemental=defaultdict(list)
    for uid,group in probes.items():
        if uid in main:
            continue
        if any(r['split']!='tolerance' or not r['dD'] for r in group):
            raise ValueError(f'Missing nominal evidence {uid}')
        d=uid[0]
        row=group[0]
        contact=dict(q_deg=row['q_deg'],xy_mm=row['measured_xy_mm'],
                     feature=row['feature'],root=row['root'])
        family=strategy(d)
        path=planner.methods(d,contact,row['weights'],family)[family]
        sha=command_hash(path)
        if (any(sha!=r['commands_sha256'] for r in group) or
                any(row[k] != r[k] for r in group for k in ('point','rank','q_deg','feature','root'))):
            raise ValueError(f'Changed signed command {uid}')
        supplemental[f'{d:g}'].append(dict(contact=contact,weights=row['weights'],commands_sha256=sha,
                                          probes=[compact(r) for r in group]))
    save(directory/'signed.json',supplemental)
    index['signed_sha256']=digest(directory/'signed.json')
    save(directory/'index.json',index)
    return measurements


def verify(directory):
    lib=WideLibrary(directory)
    for d,info in lib.layers.items():
        rows,_=lib._layer(d)
        queries=lib.resolve_many([r['xy_mm'] for r in rows],d)
        if info['split']=='blind':
            # Recompute using XY and D alone, with no access to the replay
            # index or the stored generation weights. A lookup is weaker.
            centres=[r['xy_mm'] for r in rows]
            for row,(_,valid) in zip(rows,lib.planner.invert(d,centres),strict=True):
                (solution,weights),=valid
                method=strategy(d)
                trajectory=lib.planner.methods(d,solution,weights,method)[method]
                if command_hash(trajectory)!=row['commands_sha256']:
                    raise ValueError(f'Blind regeneration mismatch at D{d} point {row["point"]}')
        for r,q in zip(rows,queries,strict=True):
            if (q['available']!=r['verified'] or q['validation']!='exact_replay'
                    or (q['available'] and command_hash(q['commands'])!=r['commands_sha256'])):
                raise ValueError(f'Lookup mismatch at D{d}, point {r["point"]}, {q["reason"]}')
    print('Verified',len(lib.layers),'layers')


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('prior',type=Path)
    p.add_argument('root',type=Path)
    p.add_argument('manifest',type=Path)
    p.add_argument('--out',type=Path)
    args=p.parse_args()
    dataset=args.out or args.root/'library'
    entries=publish(args.prior,args.root,dataset,read(args.manifest)['keys'])
    save(args.root/'measurements.json',entries)
    verify(dataset)
