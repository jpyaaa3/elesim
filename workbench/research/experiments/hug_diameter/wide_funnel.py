"""Map estimated diameter to a moving capture pocket rather than a fixed disk.

The terminal seat is specified in angles and a predicted load. The upright
reference pocket is specified by the distance from the robot midline to
the near edge and the fore-aft distance. The cylinder is never relocated
in a simulation. The operating point is optimized over a shared set of XYs.
"""
from argparse import ArgumentParser
from pathlib import Path
import numpy as np

from .wide_residual import command, NAMES, MIN, MAX, SIGMA
from .wide_align import COEFFICIENTS
from .wide_measurements import bindings, strict_reason
from .library import read,command_hash
from .reuse import write_batch,digest

POINTS=(1,9,21,45)
KNOBS=(*NAMES,'clearance','depth')
SPREAD=np.r_[SIGMA*np.array([.45,.5,.45,.55,.42,.55,.48,.36,.5,.45,.55,.46,.45,.7]),1.7,4.5]
BOUNDS=np.array([np.r_[MIN,44.,154.],np.r_[MAX,61.,222.]])


def trajectory(d,q,params):
    """Resolve q from an admissible point but close the hand around a common reference."""
    lateral,depth=params[-2:]
    return command(d,q,(-d/2.-lateral,depth),np.asarray(params[:-2]))


def fitness(row):
    if strict_reason(row)=='success':
        return 10.+row['contact_fraction']-.08*row['slip_mm']-.1*(row['duration_s']-13.)
    if not row['grasp'] or row['joint_fault']:
        return 0.
    height=min(1.,max(0.,row['max_clearance_mm']/540.))
    on_time=min(1.,row['best_hold_s']/5.)
    return (.1 + 1.2*np.log1p(10*height) + .6*row['lift'] +
            on_time*(1.5+2.*row['contact_fraction'])+.15*min(1.,max(0.,(row['tick']-705)/150.)))


def rank(root,key):
    source=read(root/'in'/f'{key}.json')
    cells=[[] for _ in source['params']]
    for p,row in bindings(root,key):
        cells[p['candidate']].append(row)
    values=np.asarray([[fitness(o) for o in items] for items in cells])
    if values.shape!=(len(cells),len(source['points'])):
        raise ValueError('Incomplete development panel')
    scores=.72*values.mean(1)+.28*values.min(1)
    for i in np.argsort(-scores,kind='stable'):
        yield dict(id=int(i),score=float(scores[i]),params=source['params'][i],
                   passed=sum(strict_reason(z)=='success' for z in cells[i]),
                   height=[round(float(z['max_clearance_mm']),1) for z in cells[i]],
                   hold=[round(z['best_hold_s'],2) for z in cells[i]])


def generate(root,d,tag,generation,*,size=120,points=POINTS,seed=99231,reference=None):
    grid=root/'geometry'/f'lattice-{d:g}.json'
    pts=read(grid)['lattice']
    rng=np.random.default_rng(seed+10*int(d)+generation)
    if generation:
        reference=f'{tag}{generation-1}-{d:g}'
    if reference:
        elite=list(rank(root,reference))
        start=np.array([r['params'] for r in elite[:12]])
        prior=digest(root/'out'/f'{reference}.json')
        # Retain independent lineages. The intermediate posture between two
        # supported branches need not be feasible.
        spread=np.maximum(SPREAD*(.60**generation),.42*start.std(axis=0))
        deterministic=start[:4]
    else:
        profiles=[(85,52.5,168.),(81,52.5,176.26),(15,52.5,176.26),(81,49.,200.),
                  (85,49.,168.),(85,52.5,176.26),(15,49.,176.26),(85,56.,188.)]
        start=np.array([COEFFICIENTS[i]+[lat,depth] for i,lat,depth in profiles])
        deterministic=start
        spread=SPREAD
        prior=None
    rows,commands,params=[],[],[]
    for attempt in range(10*size):
        if len(params)==size:
            break
        if attempt<len(deterministic):
            v=deterministic[attempt]
        else:
            anchor=start[rng.integers(len(start))]
            noise=rng.normal(size=len(spread))*spread*(.42 if attempt%3==0 else 1.)
            # Preserve the incoming trajectory in some trials to isolate
            # landing or, conversely, change only the acquisition.
            if attempt%6==1:
                noise[[0,1,2,3,6,7,11,12,14,15]]=0.
            elif attempt%6==2:
                noise[[2,3,4,5,8,9,10,13]]=0.
            v=np.round(np.clip(anchor+noise,*BOUNDS),5)
        try:
            paths=[trajectory(d,pts[j-1]['q_deg'],v) for j in points]
        except ValueError:
            continue
        for idx,cmd in zip(points,paths,strict=True):
            p=pts[idx-1]
            rows.append(dict(p['solutions'][0],point=idx,weights=p['weights'],rank=0,q_deg=p['q_deg'],
                             method=f'funnel_{len(params)}',diameter_mm=d,split='development',
                             candidate=len(params),lane=len(commands),commands_sha256=command_hash(cmd)))
            commands.append(cmd)
        params.append(v.tolist())
    if len(params)!=size:
        raise ValueError('Incomplete search panel')
    key=f'{tag}{generation}-{d:g}'
    write_batch(root/'in',key,d,rows,commands,params=params,names=KNOBS,points=points,seed=seed,
                generation=generation,reference=reference,prior=prior,chart_sha256=digest(grid))
    print(key,len(commands),flush=True)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('diameter',type=int)
    p.add_argument('generation',type=int)
    p.add_argument('--tag',default='fn')
    p.add_argument('--reference')
    args=p.parse_args()
    generate(args.root,args.diameter,args.tag,args.generation,reference=args.reference)
