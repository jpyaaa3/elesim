"""Generate paired controls, nominal tests and signed-error replays.

The controller only sees the estimate. Physics scenes are grouped by the
actual diameter because each scene has a specific density and inertia. The
estimate is selected first, then the lane is perturbed without replanning.
"""
from argparse import ArgumentParser
from pathlib import Path
import numpy as np

from .wide_core import Planner, core_rule
from .wide_geometry import digest
from .reuse import write_batch
from .library import command_hash

# Mark three different contact-chart boundaries and an interior, in advance.
PROBES = (1, 9, 21, 45)
RADII = (1, 2, 5, 10, 20)
DIRECTIONS = tuple(range(0,360,45))
DIAMETER_OFFSETS = (-5, -2, 2, 5)


def strategy(d):
    if 100 < d < 172.5:
        return core_rule(d)
    from .wide_rules import select
    return select(d)


def plan_at(planner,d,point,controls=False,rank=0):
    sol = dict(point['solutions'][rank], q_deg=point['q_deg'])
    w = point['weights']
    chosen = strategy(d)
    methods = planner.methods(d,sol,w,chosen,controls=controls)
    merged = {}
    for label, path in methods.items():
        if isinstance(path,str):
            key = label
        else:
            key = command_hash(path)
        if key not in merged:
            merged[key] = ([],path)
        merged[key][0].append(label)
    for labels,path in merged.values():
        selected = chosen in labels
        row = dict(sol, point=point['point'], rank=rank, weights=w, estimated_diameter_mm=d,
                   measured_xy_mm=sol['xy_mm'], family=chosen if selected else labels[0],
                   method='wide' if selected else labels[0], aliases=labels)
        if isinstance(path,str):
            row['unsupported'] = path
        else:
            row['commands_sha256'] = command_hash(path)
        yield row,path


def place(row, actual, radius, angle, split):
    radians = np.deg2rad(angle)
    shift = radius*np.array([np.cos(radians), np.sin(radians)])
    return dict(row, diameter_mm=actual, split=split,
                xy_mm=(row['measured_xy_mm']+shift).tolist(),radius=radius,direction=angle)


def tests(planner, actual, *, controls, probes):
    for estimate in [actual]+[actual-e for e in DIAMETER_OFFSETS if probes and 50 <= actual-e <= 250]:
        nominal = actual == estimate
        for p in planner.lattice(estimate):
            probe = probes and p['point'] in PROBES
            if not nominal and not probe:
                continue
            for row, path in plan_at(planner,estimate,p,controls and nominal):
                main = row['method']=='wide'
                if nominal:
                    yield place(row,actual,0,0,'nominal' if main else 'control'),path
                if not (main and probe):
                    continue
                if not nominal:
                    yield place(row,actual,0,0,'tolerance'),path
                radii = RADII if nominal else ((2,) if abs(actual-estimate)==2 else ())
                for r in radii:
                    for angle in DIRECTIONS:
                        yield place(row,actual,r,angle,'tolerance'),path


def write(root,key,d,experiments,**info):
    rows,commands = [],[]
    for item, path in experiments:
        item = dict(item)
        if isinstance(path,str):
            if item.get('unsupported') != path:
                raise ValueError('Unrecorded exclusion')
        else:
            item['lane'] = len(commands)
            commands.append(path)
        rows.append(item)
    write_batch(root/'in',key,d,rows,commands,**info)
    print(key,len(commands),len(rows),flush=True)


def prepare(planner,root,d,tag,revision=''):
    if tag not in ('pair','live','baseoff','boundary'):
        raise ValueError('Unknown comparison cohort')
    items=tests(planner,d,controls=tag=='pair',probes=tag in ('pair','live'))
    if tag=='boundary':
        items=((dict(row,split='boundary'),path) for row,path in items)
    write(root,f'{revision}{tag}-{d:g}',d,items,chart_sha256=digest(root/'geometry'/f'lattice-{d:g}.json'),
          policy=strategy(d),design='wide-v1')


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument('prior',type=Path)
    p.add_argument('root',type=Path)
    p.add_argument('tag')
    p.add_argument('diameters',nargs='+',type=float)
    p.add_argument('--revision',default='',help='Fresh filename prefix when revising a study')
    args=p.parse_args()
    if args.revision and not args.revision.isalnum():
        p.error('Use an alphanumeric revision')
    planner=Planner(args.prior)
    for d in args.diameters:
        prepare(planner,args.root,d,args.tag,args.revision)


if __name__=='__main__':
    main()
