"""Cross-entropy search over a yaw-free catch and its release onto a support.

No scene feedback enters a command. Each individual is shared across positions.
A shaped score only ranks development individuals, never adjudicates a trial.
"""
from argparse import ArgumentParser
from pathlib import Path
import numpy as np

from .blend import TICKS, validate
from .extension_transfer import _ramp
from .wide_lift_acquire import tangent
from .wide_lift_seat import saddle
from .wide_sweep import pieces, SCALE
from .wide_measurements import bindings, strict_reason
from .reuse import write_batch, digest
from .library import read, command_hash

# Degrees of total bend, ticks and mm except the terminal jaw load.
NAMES=('proximal','squeeze','prox_release','dist_release','prox_span','middle',
       'phase','stroke','duration','cap','end_pressure','stroke_start','jaw_lead','relax')
DEFAULT=np.array([-10.,11.,24.,46.,176.,-4.,0.,6.,210.,-5.,.18,-12.,0.,0.])
SIGMA=np.array([6.,4.,13.,19.,36.,3.5,12.,9.,18.,3.,.3,25.,10.,1.])
MIN=np.array([-21.,0.,13.,20.,88.,-12.,-34.,0.,185.,-17.5,.08,-90.,-12.,-4.])
MAX=np.array([8.,20.,95.,110.,285.,9.,42.,45.,342.,-3.,3.,60.,16.,4.])
PANEL=(1,21,45)


def command(d,q,xy,params):
    """Use the upright tangents, then drive the claw and near link on separate clocks."""
    (push,clamp,elbow,dist,span,sag,lead,stroke,rate,cap,load,start,advance,relax)=params
    if np.any(params<MIN) or np.any(params>MAX) or not np.isfinite(params).all():
        raise ValueError('Residual outside development bounds')
    u,v=tangent(d,tuple(q),tuple(xy),round(float(stroke),5),0.)['q_command_deg']
    a,b=saddle(d,float(cap),float(load))['q_command_deg']
    begin=664.-lead
    end=begin+rate
    out=np.empty((len(TICKS),4))
    out[:,0]=pieces((0,-120),(240,-120),(540,-stroke),(664+start,-stroke),
                    (664+start+max(68.,stroke*2.3),0.))
    out[:,1]=pieces((0,0),(325,0),(525,-90),(begin,-90),(end,0))
    # Ensure each unladen transition has headroom before load transfer.
    out[:,2]=pieces((0,-170),(360,50),(470,50),(min(643.,676.-(13.-push)*1.42),u+13.),
                    (676.,u+push),(664.+elbow,u+push),(664.+elbow+span,a))
    out[:,3]=pieces((0,170),(360,-38),(min(639.,683.-(11.+clamp)*1.42)-advance,v+11.),
                    (683.-advance,v-clamp),(max(684.-advance,664.+dist),v-clamp),(end+4.,b+relax),
                    (end+220.,b))
    out[:,3]+=sag*(_ramp(TICKS,689.,750.)-_ramp(TICKS,759.,end+10.))
    return validate(out*SCALE)


def score(z):
    if strict_reason(z)=='success':
        return 9.+.4*(1-min(z['slip_mm']/10,1.))+.2*(1-z['duration_s']/20)
    # Avoid ranking a cylinder flicked onto the ground as a lift. Favour
    # real clearance while both faces still have contact, then hold length.
    if not z['grasp']:
        return -.5+(.2 if z['first_both_tick'] is not None else 0.)
    height=max(0.,min(560.,z['max_clearance_mm']))
    f=min(1.,max(0.,1.-abs(z['terminal_q'][1])*2/np.pi))
    return (.35 + .8*np.log1p(height/10.) + .45*f + .6*z['lift']
            + .5*z['best_hold_s'] - .25*z['joint_fault'])


def ranking(root,key):
    rows=read(root/'in'/f'{key}.json')
    n=len(rows['params'])
    cells=[[] for _ in range(n)]
    for p,o in bindings(root,key):
        cells[p['candidate']].append(o)
    if any(len(c)!=len(rows['points']) for c in cells):
        raise ValueError('Incomplete position panel')
    evals=np.asarray([[score(x) for x in group] for group in cells])
    fitness=.6*evals.mean(1)+.4*evals.min(1)
    ids=np.argsort(-fitness,kind='stable')
    for i in ids:
        yield dict(id=int(i), score=float(fitness[i]), params=rows['params'][i],
                   outcome=[(strict_reason(x),round(x['max_clearance_mm'],1),x['best_hold_s']) for x in cells[i]])


def prepare(root,d,tag,gen,*,size=144,points=PANEL,seed=19171,initial=None):
    grid=root/'geometry'/f'lattice-{d:g}.json'
    chart=read(grid)['lattice']
    prior=None
    if gen:
        key=f'{tag}{gen-1}-{d:g}'
        prior=digest(root/'out'/f'{key}.json')
        top=list(ranking(root,key))
        elite=np.array([x['params'] for x in top[:max(8,size//9)]])
        center=elite.mean(0)
        radius=np.maximum(elite.std(0),SIGMA*(.68**gen))
        seeds=[elite[0],center]
        lower=elite
    else:
        center=np.asarray(DEFAULT if initial is None else initial)
        radius=SIGMA
        seeds=[center]
        lower=np.stack(seeds)
    rng=np.random.default_rng(seed+int(d*10)*101+gen)
    params=[]
    rows=[]
    paths=[]
    for attempt in range(10*size):
        if len(params)==size:
            break
        if attempt<len(seeds):
            v=seeds[attempt]
        else:
            base=center if attempt%2 else lower[rng.integers(len(lower))]
            v=np.clip(rng.normal(base,radius),MIN,MAX)
        # Reduce duplicate static inverse solves. The same values applied at
        # every position are retained exactly, with no trajectory clipping.
        v=np.round(v,5)
        try:
            cmds=[command(d,chart[i-1]['q_deg'],chart[i-1]['solutions'][0]['xy_mm'],v) for i in points]
        except ValueError:
            continue
        for i,c in zip(points,cmds,strict=True):
            pt=chart[i-1]
            rows.append(dict(pt['solutions'][0],weights=pt['weights'],q_deg=pt['q_deg'],point=i,rank=0,
                             diameter_mm=d,split='development',candidate=len(params),method=f'candidate{len(params)}',
                             lane=len(paths),commands_sha256=command_hash(c)))
            paths.append(c)
        params.append(v.tolist())
    if len(params)!=size:
        raise ValueError('Insufficient executable individuals')
    name=f'{tag}{gen}-{d:g}'
    write_batch(root/'in',name,d,rows,paths,params=params,names=NAMES,points=points,seed=seed,
                generation=gen,prior=prior,chart_sha256=digest(grid))
    print(name,len(rows),flush=True)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('diameter',type=float)
    p.add_argument('iteration',type=int)
    p.add_argument('--tag',default='ce')
    p.add_argument('--initial',type=float,nargs=len(DEFAULT))
    p.add_argument('--size',type=int,default=144)
    a=p.parse_args()
    prepare(a.root,a.diameter,a.tag,a.iteration,size=a.size,initial=a.initial)
