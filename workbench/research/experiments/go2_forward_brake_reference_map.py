"""Interpolate load-tested stop references using only joint sensors at the brake request."""
import argparse
import csv
from pathlib import Path
import numpy as np


def project(model,sensors):
    return np.clip((sensors-model['mean'])/model['scale'],-4,4)@model['projection']


def reference_weights(model,sensors,width):
    coordinates=project(model,sensors)
    distance=((coordinates[:,None]-model['centers'][None])**2).mean(2)
    logweights=-distance/np.maximum(width[:,None],.03)**2
    weights=np.exp(logweights-logweights.max(axis=1,keepdims=True))
    return weights/weights.sum(1,keepdims=True)


def fit(directory,out):
    with (directory/'scores.csv').open() as stream:
        rows=list(csv.DictReader(stream))
    with np.load(directory/'brake-joints.npz') as d:
        traces=d['joints']
    sensors=traces[0]
    mean=sensors.mean(0)
    scale=np.maximum(sensors.std(0),.002)
    _,s,v=np.linalg.svd((sensors-mean)/scale,full_matrices=False)
    projection=v[:6].T*np.sqrt(len(rows))/s[:6]
    model=dict(mean=mean,scale=scale,projection=projection)
    coords=project(model,sensors)
    slip=np.array([float(row['slip_m']) for row in rows])
    passed=np.array([bool(row['hold_s']) and abs(float(row['stop_error_m']))<.048
                     and abs(float(row['error_m']))<.048 for row in rows])&(slip<.0099)
    # Eight centres cover different observed postures. Each stored trajectory is
    # an average over successful neighbouring demonstrations, selected using
    # the training bank only.
    eligible=np.flatnonzero(passed)
    selected=[eligible[np.argmin(slip[eligible])]]
    for _ in range(7):
        d=((coords[eligible,None]-coords[selected][None])**2).mean(2).min(1)
        selected.append(eligible[np.argmax(d)])
    model['centers']=coords[selected]
    d=((coords[selected,None]-coords[eligible][None])**2).mean(2)
    w=np.exp(-(d-d.min(1,keepdims=True))/.5**2)
    w/=w.sum(1,keepdims=True)
    model['traces']=np.einsum('ce,tej->tcj',w,traces[:,eligible])
    np.savez_compressed(out,**model)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('directory',type=Path)
    p.add_argument('out',type=Path)
    a=p.parse_args()
    fit(a.directory,a.out)
