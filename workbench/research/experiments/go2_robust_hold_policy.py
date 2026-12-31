"""Isolated study of an extra learned channel during measured four-foot hold."""
from contextlib import contextmanager
from pathlib import Path
import runpy

import numpy as np

if __name__=='__main__':
    import elesim_sim.robot.go2 as go
    go.__path__.insert(0,str(Path(__file__).parent))

if __package__:
    from . import go2_robust_actor as actor, go2_robust_rail as rail
    from .go2_robust_hold_drag import basis
else:
    import go2_robust_actor as actor, go2_robust_rail as rail
    from go2_robust_hold_drag import basis

ctx=rail.ctx
CHANNELS=(*actor.CHANNELS,'hold_drag')
DECISIONS=(*CHANNELS,'steer_transfer','translate_transfer')
FEATURES=(*rail.FEATURES[:-4],'vx_div_0.1','side_vy_div_0.1','speed_div_0.1','hold_age',*rail.FEATURES[-4:])
SHAPE=(len(ctx.FAMILIES)*len(DECISIONS),len(FEATURES))


def expand(w):
    if w.shape!=rail.SHAPE:
        raise ValueError('expected rail warm start')
    data=w.reshape(len(ctx.FAMILIES),9,-1)
    rows=np.insert(data,7,0.,axis=1).reshape(SHAPE[0],-1)
    return np.column_stack((rows[:,:-4],np.zeros((len(rows),4)),rows[:,-4:]))


class HoldPolicy(rail.RailPolicy):
    feature_names=FEATURES

    def reset(self):
        super().reset()
        self.entered=None
        self.first_load=None

    def features(self,k,s,side):
        f=super().features(k,s,side)
        if f is None:
            return None
        vx,vy,_=actor.body(s)
        age=0 if self.entered is None else k-self.entered
        extra=np.clip([vx/.1,side*vy/.1,np.hypot(vx,vy)/.1,age/30.],-1.,1.)
        return np.r_[f[:-3],extra,f[-3:]]

    def step(self,k,s,u,phase,reference):
        if phase!='hold':
            self.entered=self.first_load=None
        elif self.entered is None:
            self.entered=k
        output=super().step(k,s,u,phase,reference)
        if self.entered is None:
            return output
        timestamp=self.clocks[-1][1]
        if min(s.loads[0])<=12.:
            self.first_load=None
        elif self.first_load is None:
            self.first_load=timestamp
        if output is None or self.first_load is None or self.first_load>=timestamp:
            return output
        direction=basis(s,reference,k-self.entered)
        if not np.any(direction):
            return output
        f=self.features(k,s,np.sign(self.last[2]) or np.sign(self.last[1]))
        if f is None:
            return output
        idx,gain=self.choose(k,7,f)
        self.trace[-1][7]=idx
        return output+gain*direction


@contextmanager
def active():
    with rail.active():
        state=(ctx.VERSION,ctx.FEATURES,ctx.SHAPE,ctx.ContextPolicy,ctx.DECISIONS,
               ctx.CHANNELS,ctx.SCALE,actor.CHANNELS)
        try:
            ctx.VERSION,ctx.FEATURES,ctx.SHAPE,ctx.ContextPolicy=5,FEATURES,SHAPE,HoldPolicy
            ctx.DECISIONS,ctx.CHANNELS,ctx.SCALE=DECISIONS,CHANNELS,np.r_[ctx.SCALE,1.]
            actor.CHANNELS=CHANNELS
            yield
        finally:
            (ctx.VERSION,ctx.FEATURES,ctx.SHAPE,ctx.ContextPolicy,ctx.DECISIONS,
             ctx.CHANNELS,ctx.SCALE,actor.CHANNELS)=state


if __name__=='__main__':
    with active():
        runpy.run_module('go2_compound_trial',run_name='__main__')
