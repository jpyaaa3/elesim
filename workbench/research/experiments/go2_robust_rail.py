"""Isolated simulation study of measured slide state during four-axis arm sweeps."""
from contextlib import contextmanager
from hashlib import sha256
import json
from pathlib import Path
import runpy

import numpy as np

if __name__=='__main__':
    # Load the same pinned Home Gait package as the standard trial entry.
    import elesim_sim.robot.go2 as go
    go.__path__.insert(0,str(Path(__file__).parent))

if __package__:
    from . import go2_robust_context as ctx, go2_compound_domains as domains
else:
    import go2_robust_context as ctx, go2_compound_domains as domains

# Preserve the last four fields used to identify landing and stride events.
FEATURES=(*ctx.FEATURES[:-4],'slide_m_from_home_div_0.12','slide_mps_div_0.25',*ctx.FEATURES[-4:])
SHAPE=(ctx.SHAPE[0],len(FEATURES))
ORIGINAL=domains.arm_target
A=(-.012,*np.deg2rad([35.,-28.,24.]))
B=(-.115,*np.deg2rad([-35.,-24.,18.]))
KNOTS=(0,90,190,290,390,490,650)
POSES=(domains.HOME,A,B,A,B,domains.CAPTURE,domains.HOME)
CERT='dedea55ad6e0f77244500440a49386de37291021d174be98a52633e28db2ebb6'


def inputs(q,v):
    if not np.isfinite([q,v]).all():
        raise ValueError('nonfinite slide encoder')
    return np.clip([(float(q)-domains.HOME[0])/.12,float(v)/.25],-1.,1.)


class RailPolicy(ctx.ContextPolicy):
    feature_names=FEATURES

    def features(self,k,s,side):
        f=super().features(k,s,side)
        if f is None:
            return None
        return np.r_[f[:-3],inputs(self.arm[0],self.arm[12]),f[-3:]]


def trajectory(k, durations=KNOTS):
    if k<0 or int(k)!=k:
        raise ValueError('bad arm tick')
    if k>=durations[-1]:
        return np.array(domains.HOME)
    i=int(np.searchsorted(durations,k,side='right'))-1
    t=(k-durations[i])/(durations[i+1]-durations[i])
    f=t*t*t*(10+t*(-15+6*t))
    return np.asarray(POSES[i])+f*(np.asarray(POSES[i+1])-POSES[i])


def seal(certificate):
    return sha256(json.dumps(certificate,sort_keys=True,allow_nan=False).encode()).hexdigest()


def arm_target(c,k):
    if 'rail_certificate' not in c:
        return ORIGINAL(c,k)
    if k==0:
        cert=c['rail_certificate']
        if (c.get('split') not in ('train','development') or not c.get('dynamic')
                or not c.get('arm_diagnostics') or not c.get('release_arm_servo')
                or c['n']<KNOTS[-1] or seal(cert)!=CERT or cert['reference']!=c['arm_certificate']
                or not np.array_equal(cert['poses'],POSES) or tuple(cert['ticks'])!=KNOTS):
            raise ValueError('unregistered dynamic arm')
    return trajectory(k)


@contextmanager
def active():
    """One isolated worker or offline replay, never the installed runtime."""
    if ctx.VERSION!=3 or domains.arm_target is not ORIGINAL:
        raise RuntimeError('unexpected nested study')
    state=ctx.VERSION,ctx.FEATURES,ctx.SHAPE,ctx.ContextPolicy,domains.arm_target
    try:
        ctx.VERSION,ctx.FEATURES,ctx.SHAPE,ctx.ContextPolicy=4,FEATURES,SHAPE,RailPolicy
        domains.arm_target=arm_target
        yield
    finally:
        ctx.VERSION,ctx.FEATURES,ctx.SHAPE,ctx.ContextPolicy,domains.arm_target=state


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--plan',required=True,type=Path)
    parser.add_argument('--boot',required=True,action='store_true')
    args=parser.parse_args()
    cases=json.loads(args.plan.read_text())
    for c in cases:
        if 'rail_certificate' not in c or 'evidence' in c:
            raise ValueError('rail study only')
        arm_target(c,0)
    with active():
        runpy.run_module('go2_compound_trial',run_name='__main__')
