"""Fit a shared mirrored Cartesian braking impulse on matched left-only contact trajectories."""
import argparse
from pathlib import Path

import numpy as np

import go2_diagonal_impulse as imp
from go2_diagonal_mirror import replay
from go2_diagonal_pad_impulse_fit import PadPulse
from go2_diagonal_replay_policy import load_brake
from go2_diagonal_shared_step import shared_step


class WrenchWindows(PadPulse):
    """Bend the early and receiving legs with longitudinal, lateral and vertical pad forces."""

    def filter_motor_effort(self, plant, t, lanes, tau, q, dq):
        result = super().filter_motor_effort(plant, t, lanes, tau, q, dq)
        ids = lanes[self.impulse.enabled[lanes] & (self.goal[lanes, 0] < 0) &
                    (t[lanes] < .38) & np.any(self.wrench[lanes] != 0., axis=1)]
        if not len(ids):
            return result
        side = np.sign(self.goal[ids, 1])
        order = np.where(side[:, None] < 0, [1,0,3,2], [0,1,2,3])
        local = self.wrench[ids].reshape(-1, 2, 4, 3)
        weight = np.clip((t[ids] - .075)/.065, 0., 1.)
        value = (1.-weight[:,None,None])*local[:,0] + weight[:,None,None]*local[:,1]
        force = value[np.arange(len(ids))[:,None], order]
        travel = self.travel[ids]
        across = travel[:,::-1]*[-1.,1.]*side[:,None]
        horizontal = force[:,:,:1]*travel[:,None] + force[:,:,1:2]*across[:,None]
        world = 16.*np.concatenate((horizontal, force[:,:,2:]), axis=2)
        feet = self.log['feet'][-1][ids]
        load = self.log['load'][-1][ids]
        # Pre-impact, permit the pad to approach its landing point. After the
        # first support exchange, reserve force for legs bearing measured load.
        gate = (1.-weight[:,None])*np.clip((.08-feet[:,:,2])/.04,0,1)
        gate += weight[:,None]*np.clip(load/30.,0,1)
        world *= gate[:,:,None]*np.clip((.38-t[ids])/.05,0,1)[:,None,None]
        jac = np.stack([plant.robot.get_jacobian(foot,[-.002,0.,0.])[ids,:3].cpu().numpy()
                        for foot in plant.feet], axis=1)[:,:,:,plant.legs]
        delta = np.einsum('nfij,nfi->nj',jac,world)
        result[ids] += delta*np.minimum(1.,12./np.maximum(.01,abs(delta).max(1)))[:,None]
        return result


def make_study(args, goals, wrench, limits=None):
    study=load_brake(args.brake,args.reference,goals,adaptive_controller=WrenchWindows)
    if not isinstance(study,WrenchWindows):
        raise ValueError('Expected the packaged adaptive-impact brake')
    study.distances=limits
    study.wrench = wrench
    return study


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('actor','reference','brake','out'):
        p.add_argument(k,type=Path)
    mode=p.add_mutually_exclusive_group(required=True)
    mode.add_argument('--references',type=Path)
    mode.add_argument('--model',type=Path)
    p.add_argument('--updates',type=int,default=5)
    p.add_argument('--left-validation',action='store_true')
    p.add_argument('--encoder')
    p.add_argument('--video-start',type=int,default=4)
    a=p.parse_args()
    imp.KNOTS=imp.FINE_KNOTS
    if a.model:
        with np.load(a.model) as z: w=z['wrench']
        if a.left_validation:
            rng=np.random.default_rng(19082)
            starts=[(wait+int(rng.choice([-2,-1,1,2])),h+rng.uniform(-.016,.016))
                    for wait,h in imp.STARTS]
            goals=np.tile([(.8,.35),(-.8,.35)],(16,1))
            wrench=np.tile(np.vstack((np.zeros((2,24)),w,w)),(8,1))
            plant=imp.Plant(16)
            actor=imp.DiagonalPolicy(a.actor)
            for reflected in (False,True):
                replay(a.actor,a.out/('reflected' if reflected else 'original'),
                       [s for s in starts for _ in range(2)],plant=plant,policy=actor,
                       brake_study=make_study(a,goals,wrench),left_only=True,
                       reflect_left_warmup=reflected)
            return
        goals=np.tile([(x,y) for x in (.8,-.8) for y in (.35,-.35)],(8,1))
        replay(a.actor,a.out,imp.STARTS,a.encoder,make_study(a,goals,np.tile(w,(32,1))),a.video_start)
        return
    with np.load(a.references) as z:bounds=z['metrics'][:,:2,:,2:4].min(1)
    rng=np.random.default_rng(2721)
    starts=[(w+int(rng.choice([-1,1])),h+rng.uniform(-.012,.012)) for w,h in imp.STARTS]
    rng=np.random.default_rng(45171)
    directions=12
    candidate=np.zeros(24)
    proposals=np.zeros((6,24))
    pop=1+2*directions+len(proposals)
    goals=np.tile([(.8,.35),(-.8,.35)],(8*pop,1))
    plant=imp.Plant(8*pop)
    actor=imp.DiagonalPolicy(a.actor)
    a.out.mkdir(parents=True,exist_ok=True)
    for it in range(a.updates):
        basis=np.linalg.qr(rng.normal(size=(24,directions)))[0].T
        eps=(.8,1.25,.45)[it%3]
        samples=np.vstack((candidate,candidate+eps*basis,candidate-eps*basis,proposals))
        wrench=np.tile(np.repeat(samples,2,axis=0),(8,1))
        responses=[];metrics=[]
        for batch,reflected in enumerate((False,True)):
            limit=np.concatenate((np.tile([10.,.25],(8,2,1)),bounds[8*batch:8*batch+8]),axis=2)
            limits=np.repeat(limit[:,None],pop,axis=1).reshape(-1,4)
            study=make_study(a,goals,wrench,limits)
            replay(a.actor,a.out/'scratch',[s for s in starts for _ in samples],brake_study=study,
                   plant=plant,policy=actor,left_only=True,reflect_left_warmup=reflected)
            responses.extend(study.response.reshape(8,pop,2,54)[:,:,1])
            metrics.extend(study.metrics.reshape(8,pop,2,5)[:,:,1])
        y=np.asarray(responses);m=np.asarray(metrics)
        ratio=m[:,:,2:4]/bounds[:,None,1]
        ok=(ratio<=1.).all(2)&(m[:,:,4]>0)&(m[:,:,0]<=10.)&(m[:,:,1]<=.25)
        loss=np.maximum(m[:,:,0]/10.,m[:,:,1]/.25)+12*np.maximum(ratio-1,0).sum(2)+6*(1.-m[:,:,4])
        # Keep the current policy eligible. Solve separately around close-to-
        # feasible, typical and worst entries to avoid one limiting contact
        # consuming the entire trust region.
        order=np.argsort(loss[:,0])
        for j,subset in enumerate((order[:5],order,order[-5:])):
            v=y[subset]
            delta=shared_step(v[:,0],v[:,1:1+directions],v[:,1+directions:1+2*directions],basis,eps)
            proposals[2*j:2*j+2]=np.clip(candidate+np.array([.55,1.25])[:,None]*delta,-4.,4.)
        best=np.lexsort((loss.mean(0),-ok.sum(0)))[0]
        candidate=samples[best].copy()
        np.savez_compressed(a.out/'fit.npz',wrench=candidate,metrics=m,candidates=samples,
                            passed=ok,selected=best,updates=it+1)
        print('left rear wrench',it+1,'/',a.updates,'matched passes',ok[:,best].sum(),
              'median mm',np.median(m[:,best,0]),flush=True)


if __name__=='__main__':
    main()
