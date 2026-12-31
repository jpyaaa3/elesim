"""A small feedback actor for demonstration-initialized PPO.

Inputs use the 21 observation convention. Gaussian basis centres form an
unordered vocabulary of joint configurations. No clock, index, reference
action, goal command or recorded state can be supplied during execution.
"""
import json
from pathlib import Path
import numpy as np

from ..hug_c.control import action_rates, command_bounds
from .blend import validate

SCALE = np.array([1.,1.,5.,5.])


def features(x, centres, width):
    e = x[:,None,:] - centres[None,:,:]
    logit = -(e*e).sum(axis=-1) / (2 * width**2)
    basis = np.exp(logit-logit.max(axis=1,keepdims=True))
    basis /= basis.sum(axis=1,keepdims=True)
    return np.column_stack((basis, np.sum(basis[:,:,None]*e, axis=1)))


def fit(commands,settings,*,seed=42,width=.83,ridge=.002):
    """Ridge regression on demonstrated state/action pairs plus local disturbances."""
    s = settings['action_ticks']
    rate = action_rates(settings)
    x = validate(commands)[::s] / rate
    du = np.diff(x,axis=0)
    active = np.flatnonzero(np.linalg.norm(du,axis=1)>1e-6)
    if not len(active) or active[-1]+6>len(du) or np.max(abs(du))>1.0001:
        raise ValueError('Expected a moving demonstration with a terminal plateau')
    n = active[-1]+1
    # Space centres by joint distance. Shuffle them so there is no temporal index.
    rng = np.random.default_rng(seed)
    centres = [x[0]]
    for point in x[1:n+1]:
        if np.min(np.linalg.norm(point-centres,axis=1)) >= .85:
            centres.append(point)
    centres = rng.permutation(centres)
    # A deviation normal to a taught flow should decay rather than accumulate.
    ids = np.repeat(np.arange(n+5),32)
    noise = rng.normal(0.,.115,(len(ids),4))
    noise[::4]=0.
    samples = x[ids]+noise
    phi = features(samples,centres,width)
    goal = du[ids]-.6*noise
    a = phi.T@phi+ridge*np.eye(phi.shape[1])
    w = np.linalg.solve(a,phi.T@goal)
    return Field(rate,centres,width,np.vstack((w,np.zeros((4,4)))))


class Field:
    def __init__(self,rate,centres,width,w,metadata=None):
        self.rate = np.asarray(rate,float)
        self.centres = np.asarray(centres,float)
        self.width = float(width)
        self.w = np.asarray(w,float)
        self.metadata = metadata
        if (self.centres.shape!=(len(self.centres),4) or not len(self.centres)
                or self.w.shape!=(len(self.centres)+8,4) or self.rate.shape!=(4,)
                or np.min(self.rate)<=0 or self.width<=0
                or not all(np.isfinite(v).all() for v in (self.centres,self.rate,self.width,self.w))):
            raise ValueError('Invalid velocity actor')

    def __call__(self,obs):
        x = np.atleast_2d(obs)
        if x.shape[1]!=21 or not np.isfinite(x).all():
            raise ValueError('Expected 21 finite observations')
        u = x[:,4:8]/(SCALE*self.rate)
        lag = (x[:,:4]-x[:,4:8])/(SCALE*self.rate)
        return np.column_stack((features(u,self.centres,self.width),lag)) @ self.w

    def save(self,path,meta):
        with Path(path).open('xb') as f:
            np.savez_compressed(f,schema='elesim-hug-velocity-actor-v1',centres=self.centres,
                                rate=self.rate,width=self.width,w=self.w,metadata_json=json.dumps(meta,allow_nan=False))

    @classmethod
    def load(cls,path):
        with np.load(path,allow_pickle=False) as f:
            if str(f['schema'])!='elesim-hug-velocity-actor-v1':
                raise ValueError('Invalid velocity actor schema')
            return cls(f['rate'],f['centres'],f['width'],f['w'],json.loads(str(f['metadata_json'])))


def rollout(actor,starts,settings,*,steps=200):
    """Kinematic check only. Real acceptance always evaluates the actor in Genesis."""
    low,high = command_bounds(settings)
    state = np.array(starts,dtype=float)
    rows = [state]
    features = np.zeros((len(starts),21))
    for _ in range(steps):
        features[:,:4] = features[:,4:8] = state*SCALE
        state = np.clip(state+np.clip(actor(features),-1,1)*actor.rate,low,high)
        rows.append(state)
    return np.stack(rows,axis=1)
