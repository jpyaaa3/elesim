"""Deterministic phase, command and holdout registry. This does not launch the simulator."""
import itertools
import json
from pathlib import Path
import numpy as np

KEYS = ('WQ','SE','WE','SQ','AQ','AE','DQ','DE')


def velocity(key):
    return np.array([.8*(('W' in key)-('S' in key)),.35*(('A' in key)-('D' in key)),
                     .8*(('Q' in key)-('E' in key))])


def row(name,path,key,**kw):
    return dict(name=f'{name}-{path}-{key}',path=path,key=key,film=False,**kw)


def holdout(paths):
    for j,mu in enumerate((.95,.98,1.02,1.05,1.),1):
        for i,key in enumerate(KEYS):
            z=(i+j)%len(paths)
            for path in paths[z:]+paths[:z]:
                yield row('F'+str(j),path,key,mu=mu,seed=1215100+j,n=362 if j==5 else 350)


def selection(path):
    for i,mu in enumerate((.97,1.03),1):
        for key in KEYS:
            yield row(f'S{i}',path,key,mu=mu,seed=1215030+i)


def probes():
    for key in ('WQ','SE','AQ','DQ'):
        for tag,sign in (('zero',0),('repeat',0),('minus',-1),('plus',1)):
            delta=velocity(key)*[.1,.1,0]*sign
            yield row('effect-'+tag,'B',key,probe=delta.tolist(),n=200)
    for sign in (-1,1):
        yield row('effect-yaw'+str(sign),'B','WQ',probe=[0,0,.08*sign],n=200)


def variable(path,dev=False):
    for i,scale in enumerate(((.45,.7),) if dev else ((.37,.73),(.82,.46))):
        for key in KEYS:
            v=velocity(key)*[scale[0],scale[0],scale[1]]
            yield row(('dev' if dev else '')+f'V{i}',path,key,cmd=v.tolist())
    for key in map(''.join,itertools.product('WS','AD','QE')):
        v=velocity(key)*([.55,.55,.65] if dev else [.5,.5,.5])
        yield row('devV3' if dev else 'V3',path,key,cmd=v.tolist())


def transitions(path,dev=False):
    phases=[-1] if dev else list(range(24))
    for p in phases:
        k=217 if dev else 210+p*2
        for key in KEYS:
            for reverse in (False,True):
                a,b=(key,key[0]) if reverse else (key[0],key)
                yield row(f'T{p:02d}r{int(reverse)}',path,key,cmd=velocity(a).tolist(),
                          switch=[[k,velocity(b).tolist()],[k+180,velocity(a).tolist()]],n=k+380)


def reversals(path):
    for i,(a,b) in enumerate((('W','S'),('S','W'),('A','D'),('D','A'),('Q','E'),('E','Q'),
                              ('W','W'),('S','S'))):
        edges=[[210,velocity(b).tolist()]] if i<6 else [[210,[0,0,0]],[350,velocity(b).tolist()]]
        yield row(f'flip{i}',path,a,switch=edges,n=edges[-1][0]+200)


def save(dest, rows):
    rows=list(rows)
    if not rows or len(set(r['name'] for r in rows))!=len(rows):
        raise ValueError('empty/duplicate cases')
    Path(dest).write_text(json.dumps(rows,indent=1,allow_nan=False))
