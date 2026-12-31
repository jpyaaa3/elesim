"""Select and synchronize a recorded left residual using canonical contact measurements."""
import argparse
from pathlib import Path

import numpy as np

import go2_diagonal_impulse as imp
from go2_diagonal_mirror import replay
from go2_diagonal_stop import BrakeStudy


def features(q, dq, load):
    return np.concatenate((q, .022*dq, .12*np.clip(load/120., 0., 1.)), axis=-1)


class PhaseCopy(imp.CatchImpulse):
    def __init__(self, n, model, archive):
        curves = np.concatenate((model['coefficients'], model['geometry'][:,:,None]), axis=2)
        super().__init__(np.zeros((n, *curves.shape[-3:])), (model['centers'], curves), model['support_radius'])
        tables = archive['tables']
        self.poses = features(tables[:,:,:12], tables[:,:,12:24], tables[:,:,24:28])
        self.vx = archive['vx']
        self.initial_load = tables[:,0,24:28]
        # Checkpoints and replay may order waits differently. Associate a
        # trajectory with its source curve using its measured onset coordinates.
        original = np.concatenate((tables[:,0,:12],.022*tables[:,0,12:24],
                                   .05*np.clip(tables[:,0,24:28]/120.,0,1)),axis=1)
        direction = (self.vx < 0).astype(int)
        gap = np.linalg.norm(model['centers'][:,direction]-original[None], axis=2)
        if gap.min(axis=0).max() > .0001:
            raise ValueError('Left trajectory does not match its policy checkpoint')
        self.curves = curves[gap.argmin(axis=0),direction]
        self.selected = np.full(n,-1)
        self.phase = np.zeros(n, int)
        self.old_pair = np.zeros(n, bool)
        self.native = np.zeros(n, bool)

    def observe(self, time, q, dq, load, goal):
        super().observe(time,q,dq,load,goal)
        point = features(q,dq,load)
        for i in np.flatnonzero(time == 0):
            row = self.nearest_center[i]
            d = int(goal[i,0] < 0)
            self.native[i] = self.nearest_distance[i] <= self.support_radius[row,d]
            if self.native[i]:
                continue
            candidates = np.flatnonzero(self.vx == goal[i,0])
            delta = np.linalg.norm(self.poses[candidates,:7]-point[i],axis=2)
            source, phase = np.unravel_index(delta.argmin(),delta.shape)
            self.selected[i] = candidates[source]
            self.phase[i] = phase
            self.coefficients[i] = self.curves[self.selected[i]]
            force = self.initial_load[self.selected[i]]
            self.old_pair[i] = force[0]+force[3] >= force[1]+force[2]
        for i in np.flatnonzero((self.selected>=0)&(time>0)&(time<.53)):
            # Never run backwards through an impact. Advance at least one
            # sample per two ticks and stay within 50 ms of the request clock.
            tick = round(time[i]*100)
            lo = max(self.phase[i]+tick%2, tick-5)
            hi = max(lo+1,min(tick+6,self.phase[i]+4))
            costs=np.linalg.norm(self.poses[self.selected[i],lo:hi]-point[i],axis=1)
            self.phase[i] = lo+costs.argmin()

    def __call__(self,t,first,goal):
        sync=(self.selected>=0)&(t>=0)&(t<.53)
        return super().__call__(np.where(sync,self.phase*.01,t),
                                np.where(sync,self.old_pair,first),goal)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('actor','reference','seed','out','tables'):
        p.add_argument(name,type=Path)
    p.add_argument('--encoder')
    p.add_argument('--video-start',type=int,default=5)
    args=p.parse_args()
    imp.KNOTS=imp.FINE_KNOTS
    with np.load(args.seed) as m, np.load(args.tables) as tables:
        pulse=PhaseCopy(4*len(imp.STARTS),m,tables)
    replay(args.actor,args.out,imp.STARTS,args.encoder,
           BrakeStudy(args.reference,True,load_brake=True,impulse=pulse),args.video_start)


if __name__=='__main__':
    main()
