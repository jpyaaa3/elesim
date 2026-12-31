"""Compare rounded primitive expressions to the GPU's first RK2 stage."""
import itertools
from pathlib import Path
import sys

import numpy as np


def fma(a, b, c):
    return (a.astype('d') * b.astype('d') + c.astype('d')).astype('f')


def sums(parts):
    for a,b,c,d in itertools.permutations(range(4)):
        yield f'(({a}+{b})+{c})+{d}',((parts[a]+parts[b])+parts[c])+parts[d]
        yield f'({a}+{b})+({c}+{d})',(parts[a]+parts[b])+(parts[c]+parts[d])


def compare(name, oracle, options):
    results=[(int(np.count_nonzero(v != oracle)),k) for k,v in options]
    print(name,'original',results[0],'best',min(results))


def analyze(file):
    z=np.load(file)
    print(file.name)
    applied=z['forces'][:,0]*z['a4'][0,:,None]
    compare('applied',z['applied'],[('mul',applied)])
    compare('resultant',z['resultant'],sums(applied.transpose(1,0,2)))
    arms=z['a2'][0]-z['a0'][:3]
    def products(a,b):return arms[...,a],applied[...,b]
    forms=[]
    for mode in ('separate','fma_first','fma_second'):
        axes=[]
        for i in range(3):
            a,b=products((i+1)%3,(i+2)%3)
            c,d=products((i+2)%3,(i+1)%3)
            axes.append(a*b-c*d if mode=='separate' else fma(a,b,-(c*d)) if mode=='fma_first' else fma(-c,d,a*b))
        for name,result in sums(np.stack(axes,axis=-1).transpose(1,0,2)):
            forms.append((mode+' '+name,result))
    compare('torque',z['torque'],forms)
    gravity=np.array([0,0,-9.81],dtype='f')
    compare('linear',z['linear'],[('division',z['resultant']/z['a5']+gravity),('reciprocal',z['resultant']*(np.float32(1)/z['a5'])+gravity)])
    maps=z['a12'][0]; bias=z['a13'][0]; forces=applied[:,:,None,:]
    choices=[]
    for i,j,k in itertools.permutations(range(3)):
        a,b,c=(maps[...,index] for index in (i,j,k))
        x,y,w=(forces[...,index] for index in (i,j,k))
        choices.extend([(f'separate {i}{j}{k}',((a*x+b*y)+c*w)+bias),(f'fma {i}{j}{k}',fma(c,w,fma(b,y,a*x))+bias)])
    compare('motor_torque',z['motor_torque'],choices)


if __name__=='__main__':
    for arg in sys.argv[1:]: analyze(Path(arg))
