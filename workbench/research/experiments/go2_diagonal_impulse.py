"""Fit a left-canonical residual joint torque from paired Genesis stop rollouts."""
import argparse
from pathlib import Path

import numpy as np

from go2_cts_rollout import Plant
from go2_diagonal_mirror import DiagonalPolicy, replay
from go2_diagonal_stop import BrakeStudy


STARTS = [(w, h) for h in (0., .05) for w in (100,87)] + [
    (w,h) for h in (-.06,.025) for w in (94,103)]
COARSE_KNOTS = np.array([0., .055, .14, .30, .52])
FINE_KNOTS = np.array([0., .025, .055, .09, .14, .21, .30, .40, .52])
KNOTS = COARSE_KNOTS
SHAPE = (len(KNOTS)-1, 4, 3)


def resample_curves(curves, knots):
    original=COARSE_KNOTS if curves.shape[-3]==len(COARSE_KNOTS)-1 else FINE_KNOTS
    if np.array_equal(original,knots):
        return curves
    interpolation=np.stack([np.interp(knots[:-1],original,v) for v in np.eye(len(original))[:-1]],axis=1)
    return np.einsum('tp,...pfj->...tfj',interpolation,curves)


class CatchImpulse:
    """Mirror-canonical torques indexed by the support diagonal at the stop request."""

    def __init__(self, coefficients, bank=None, support_radius=None):
        self.coefficients = coefficients
        self.bank = bank
        self.support_radius = support_radius
        self.onset = None

    def observe(self, time, q, dq, load, goal):
        if self.onset is None:
            self.onset = np.zeros((len(q), 28))
            self.nearest_distance = np.full(len(q), np.nan)
            self.nearest_center = np.full(len(q), -1)
        for i in np.flatnonzero(time == 0.):
            point = np.concatenate((q[i], .022 * dq[i], .05 * np.clip(load[i] / 120., 0., 1.)))
            self.onset[i] = point
            if self.bank is None:
                continue
            centers, curves = self.bank
            direction = int(goal[i, 0] < 0.)
            distance = np.linalg.norm(centers[:, direction] - point, axis=1)
            nearest = np.argsort(distance)[:3]
            self.nearest_distance[i] = distance[nearest[0]]
            self.nearest_center[i] = nearest[0]
            radius = self.support_radius
            if radius is not None and np.ndim(radius):
                radius = radius[nearest[0], direction]
            if radius is not None and distance[nearest[0]] > radius:
                self.coefficients[i].fill(0.)
                continue
            weight = 1. / np.maximum(distance[nearest], 1.e-6)**4
            self.coefficients[i] = np.average(curves[nearest, direction], axis=0, weights=weight)

    @property
    def geometry(self):
        if self.coefficients.shape[1] == len(KNOTS):
            return self.coefficients[:, -1]
        return None

    def __call__(self, t, first, goal):
        leg = np.where(first[:, None], [0, 1, 3, 2], [1, 0, 2, 3])
        weights = np.stack([np.interp(t, KNOTS, v, left=0, right=0)
                            for v in np.eye(len(KNOTS))[:-1]], axis=1)
        torques = np.einsum('nk,nkfj->nfj', weights, self.coefficients[:, :len(KNOTS)-1])
        return torques[np.arange(len(t))[:, None], leg].transpose(0, 2, 1).reshape(-1, 12)


class FitStudy(BrakeStudy):
    def __init__(self, reference, coefficients, distances, phase_locked=False,handoff=None):
        super().__init__(reference, True, load_brake=True, impulse=CatchImpulse(coefficients),phase_locked=phase_locked,handoff=handoff)
        self.distances = distances

    def save(self, out):
        # Evaluate exactly the same 100 Hz contacts and 0.48 s yaw windows.
        ages=np.asarray(self.log['age'])
        n=ages.shape[1]
        ix=np.argmax(ages==0,axis=0)[None,:]+np.arange(221)[:,None]
        def read(key):
            return np.asarray(self.log[key])[ix,np.arange(n)]
        feet=read('feet')[...,:2]
        loaded=read('load')>1.
        anchor=feet[0].copy()
        slip=np.zeros((221,n))
        drift=np.zeros((221,n,4,2))
        for j in range(1,221):
            renew=~(loaded[j-1]&loaded[j])
            anchor[renew]=feet[j,renew]
            drift[j]=(feet[j]-anchor)*loaded[j,:,:,None]*1000.
            slip[j]=np.linalg.norm(drift[j],axis=-1).max(1)
        pos=read('pos')
        dist=np.linalg.norm(pos[:,:,:2]-pos[0,:,:2],axis=-1)*100.
        rpy=read('rpy')
        yaw=np.abs(np.diff(np.rad2deg(np.unwrap(rpy[:,:,2],axis=0))[::48],axis=0))
        rest=(abs(read('q')-self.ref['joints']).max(2)<=np.deg2rad(3))
        rest&=np.linalg.norm(read('local')[:,:,:,:2]-self.ref['feet'][:,:2],axis=-1).max(2)<=.01
        rest&=loaded.all(2)&(np.linalg.norm(read('vel')[:,:,:2],axis=2)<=.03)
        rest&=(abs(pos[:,:,2]-self.ref['body'][2])<=.01)
        rest&=(abs(rpy[:,:,:2]-self.ref['rpy'][:2]).max(2)<=np.deg2rad(1))
        stand=np.zeros(n,dtype=bool)
        for j in range(121):
            stand|=rest[j:j+101].all(0)&(np.linalg.norm(pos[j:j+101,:,:2]-pos[j,:,:2],axis=2).max(0)<=.01)
        # Signed peak displacement per leg and contact window keeps the
        # search direction observable when yaw or drift changes sign.
        signed=[]
        for begin,end in ((0,6),(6,13),(13,25),(25,48),(48,85),(85,221)):
            segment=drift[begin:end]
            peak=np.argmax(np.linalg.norm(segment,axis=-1),axis=0)
            signed.append(segment[peak,np.arange(n)[:,None],np.arange(4)].reshape(n,8)/10.)
        signed.append(np.diff(np.rad2deg(np.unwrap(rpy[:,:,2],axis=0))[::48],axis=0).T/.25)
        signed.append(np.column_stack((dist[-1],dist.max(0)))/self.distances[:,2:])
        self.response=np.column_stack(signed)
        self.metrics=np.column_stack((slip.max(0),yaw.max(0),dist[-1],dist.max(0),stand))
        excess=np.maximum(0, self.metrics[:,:4]/self.distances-1)
        self.loss=excess[:,0]+.30*excess[:,1]+2.*excess[:,2]+2.*excess[:,3]+3.*(~stand)
        normalized=self.metrics[:,:4]/self.distances
        miss=(normalized>1.+1.e-8).any(1)|~stand
        self.loss+=.10*miss+.04*(slip.max(0)/10.+yaw.max(0)/.25)
        self.loss+=.15*np.maximum(0.,normalized[:,2:]-.95).sum(1)


def response_step(coefficients, responses, winner, radius):
    """Local inverse of signed displacement, yaw and stopping-distance response."""
    x=coefficients.reshape(len(coefficients),-1)
    dx=x-x[winner]
    dy=responses-responses[winner]
    target=responses[winner].copy()
    feet=target[:48].reshape(-1,2)
    feet*=np.minimum(1.,.88/np.maximum(.001,np.linalg.norm(feet,axis=1)))[:,None]
    target[48:52]=np.clip(target[48:52],-.80,.80)
    target[52:]=np.minimum(target[52:],.975)
    change=target-responses[winner]
    margin=np.linalg.norm(responses[winner,:48].reshape(-1,2),axis=1)
    weights=np.r_[np.repeat(np.clip((margin-.60)/.4,.06,1.),2),
                  .9*np.clip(abs(responses[winner,48:52]),.25,1.),
                  5.*np.clip((responses[winner,52:]-.88)/.12,.15,1.)]
    # Invert the empirically sampled directions, penalizing long torque steps
    # and excluding points far from the current contact regime.
    near=np.exp(-.5*(dx*dx).mean(1)/max(.12,radius)**2)
    response=dy*weights
    gram=response@response.T + .025*(dx@dx.T) + np.diag(.06/np.maximum(.025,near))
    step=dx.T@np.linalg.solve(gram,response@(change*weights))
    scale=min(1.,radius/max(.001,np.sqrt(np.mean(step*step))))
    return (step*scale).reshape(coefficients.shape[1:])


def constrained_step(reference, positive, negative, directions, epsilon):
    """Invert a central difference model with slack on satisfied constraints."""
    from scipy.optimize import minimize
    jac=(positive-negative).T/(2.*epsilon)
    # Abrupt contact switches invalidate individual finite differences.
    curvature=np.linalg.norm((positive+negative)/2-reference,axis=1)
    slope=np.linalg.norm(positive-negative,axis=1)+.01
    penalty=.003*(1.+8.*curvature/slope)**2
    def objective(x):
        y=reference+jac@x
        foot=y[:48].reshape(-1,2)
        length=np.linalg.norm(foot,axis=1)
        extra=np.maximum(0.,length-.86)
        derivative=np.zeros_like(y)
        derivative[:48]=(foot*(extra/np.maximum(.001,length))[:,None]).ravel()
        yaw=y[48:52]
        angle=np.maximum(0.,abs(yaw)-.72)
        derivative[48:52]=.65*angle*np.sign(yaw)
        path=np.maximum(0.,y[52:]-.968)
        derivative[52:]=24.*path
        value=(extra@extra+.65*(angle@angle)+24.*(path@path)+np.sum(penalty*x*x))*.5
        return value,jac.T@derivative+penalty*x
    result=minimize(objective,np.zeros(len(positive)),jac=True,method='L-BFGS-B',
                    bounds=[(-1.2,1.2)]*len(positive))
    step=np.einsum('i,itfj->tfj',result.x,directions)
    return step*min(1.,1.2/max(.001,np.mean(step*step)**.5))


def fit(args):
    shape=(SHAPE[0]+int(args.geometry),4,3)
    from go2_diagonal_select_brake import read_left_limits
    base = read_left_limits(args.previous)
    rng=np.random.default_rng(481)
    pop=args.population
    starts=STARTS[::2]+STARTS[1::2] if args.all_left else [STARTS[i] for i in (0,3,4,7)]
    walk_ticks=None
    if args.coverage:
        rng_starts=np.random.default_rng(108)
        starts=list(zip(rng_starts.integers(83,112,size=args.coverage).tolist(),
                        rng_starts.uniform(-.08,.08,size=args.coverage).tolist()))
        walk_ticks=np.repeat(300+rng_starts.choice([-2,-1,0,0,1,2],size=len(starts)),pop)
    lanes=[start for start in starts for _ in range(pop)]
    limits = (np.tile([10., .25, 12., 12.], (2 * len(lanes), 1)) if args.coverage else
              np.array([base[w, h, v] for w, h in lanes for v in (.8, -.8)]))
    plant=Plant(len(lanes))
    actor=DiagonalPolicy(args.actor)
    groups=len(starts) if args.conditioned else 1
    mean=np.zeros((groups,2,*shape))
    best=mean.copy()
    sigma=np.ones_like(mean)*1.4
    previous_bank=None
    if args.coverage:
        reference=FitStudy(args.reference,np.zeros((len(limits),*shape)),limits,args.phase_locked,args.handoff)
        replay(args.actor,args.out/'calibration',lanes,brake_study=reference,left_only=True,plant=plant,policy=actor,walk_ticks=walk_ticks)
        limits[:,2:]=reference.metrics[:,2:4]
        centers=reference.impulse.onset.reshape(len(starts),pop,2,-1)[:,0]
        if args.seed:
            with np.load(args.seed) as seed:
                previous_bank=(seed['centers'],resample_curves(seed['coefficients'],KNOTS))
            for g in range(groups):
                for direction in range(2):
                    gap=np.linalg.norm(previous_bank[0][:,direction]-centers[g,direction],axis=1)
                    ix=np.argsort(gap)[:3]
                    best[g,direction]=np.average(previous_bank[1][ix,direction],axis=0,
                                                 weights=1./np.maximum(gap[ix],1.e-6)**4)
            mean=best.copy()
            sigma*=.7
    elif args.seed:
        with np.load(args.seed) as seed:
            seed_curve=resample_curves(seed['coefficients'],KNOTS)
            if args.geometry:
                spatial=seed.get('geometry',np.zeros((*seed_curve.shape[:-3],4,3)))
                seed_curve=np.concatenate((seed_curve,spatial[...,None,:,:]),axis=-3)
        best=np.broadcast_to(seed_curve,mean.shape).copy()
        mean=best.copy()
        sigma*=.35 if args.fine else .55
        if args.geometry: sigma[:,:,-1]=1.3
    out=args.out
    out.mkdir(parents=True,exist_ok=True)
    next_step=np.zeros_like(mean)
    proposals=None
    for generation in range(args.generations):
        noise=rng.normal(size=(pop,groups,2,*shape))
        candidate=np.clip(mean+sigma*noise,-7.,7.)
        candidate[0]=best
        if args.response:
            half=(pop-6)//2
            candidate[-half:]=np.clip(best-(candidate[6:6+half]-mean),-7.,7.)
        candidate[1]=mean
        if args.response and generation:
            for j,scale in enumerate((.25,.6,1.,1.6),2):
                candidate[j]=np.clip(best+scale*next_step,-7.,7.)
        if args.trust:
            half=(pop-6)//2
            epsilon=(.025,.075,.17)[generation%3]
            perturb=noise[:half]
            # Restrict some directions to the phase before the large contact
            # errors. The rest can change the subsequent yaw and Stand handoff.
            perturb[::3,:,:,len(KNOTS)//2:]=0.
            perturb[1::3,:,:,:len(KNOTS)//3]=0.
            candidate[:]=best
            candidate[1:1+half]+=epsilon*perturb
            candidate[1+half:1+2*half]-=epsilon*perturb
            if proposals is not None:
                candidate[-5:]=proposals
            candidate=np.clip(candidate,-7.,7.)
            proposals=np.zeros((5,*best.shape))
        grouped=np.broadcast_to(candidate.swapaxes(0,1),(len(starts),pop,2,*shape))
        coeff=grouped.reshape(-1,*shape)
        study=FitStudy(args.reference,coeff,limits,args.phase_locked,args.handoff)
        replay(args.actor,out/'calibration',lanes,brake_study=study,left_only=True,plant=plant,policy=actor,walk_ticks=walk_ticks)
        loss=study.loss.reshape(len(starts),pop,2)
        score=loss if args.conditioned else (.6*loss.mean(0)+.4*loss.max(0))[None]
        for group in range(groups):
            for direction in range(2):
                order=np.argsort(score[group,:,direction])
                elite=candidate[order[:max(3,pop//6)],group,direction]
                best[group,direction]=candidate[order[0],group,direction]
                if args.trust:
                    y=study.response.reshape(len(starts),pop,2,-1)[group,:,direction]
                    step=constrained_step(y[0],y[1:1+half],y[1+half:1+2*half],
                                          perturb[:,group,direction],epsilon)
                    for j,scale in enumerate((.12,.28,.58,1.,1.55)):
                        proposals[j,group,direction]=candidate[0,group,direction]+scale*step
                elif args.response:
                    response=study.response.reshape(len(starts),pop,2,-1)
                    next_step[group,direction]=response_step(candidate[:,group,direction],response[group,:,direction],
                        order[0],max(.18,float(sigma[group,direction].mean())))
                mean[group,direction]=.25*mean[group,direction]+.75*elite.mean(0)
                sigma[group,direction]=np.maximum(.10,.65*sigma[group,direction]+.35*elite.std(0))
        centers=study.impulse.onset.reshape(len(starts),pop,2,-1)[:,0]
        if args.conditioned:
            saved_centers,saved_curves=centers,best
            if previous_bank is not None:
                saved_centers=np.concatenate((previous_bank[0],centers))
                saved_curves=np.concatenate((previous_bank[1],best))
            fields={'coefficients':saved_curves,'centers':saved_centers,'phase_locked':args.phase_locked}
            if args.geometry:
                fields.update(coefficients=saved_curves[:,:,:-1],geometry=saved_curves[:,:,-1])
            np.savez(out/'impulse.npz',**fields)
        else:
            np.savez(out/'impulse.npz',coefficients=best[0])
        np.savez_compressed(out/f'generation-{generation:03d}.npz', metrics=study.metrics.reshape(len(starts),pop,2,5),
                            starts=starts,coefficients=candidate,score=score,limits=limits.reshape(len(starts),pop,2,4))
        print(generation,score.min(1).max(0),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('actor','reference','out'): p.add_argument(key,type=Path)
    global KNOTS, SHAPE
    p.add_argument('--handoff',type=float)
    p.add_argument('--phase-locked',action='store_true')
    p.add_argument('--geometry',action='store_true')
    p.add_argument('--fine',action='store_true')
    p.add_argument('--previous',type=Path)
    p.add_argument('--seed',type=Path)
    p.add_argument('--generations',type=int,default=20)
    p.add_argument('--population',type=int,default=24)
    p.add_argument('--trust',action='store_true')
    p.add_argument('--response',action='store_true')
    p.add_argument('--conditioned',action='store_true')
    p.add_argument('--coverage',type=int,default=0)
    p.add_argument('--all-left',action='store_true')
    p.add_argument('--encoder')
    p.add_argument('--calibration', action='store_true', help='Replicate left starts at four nearby headings')
    p.add_argument('--left-only', action='store_true', help='Left-only calibration replay')
    p.add_argument('--heading-offset', type=float, default=0., help='Evaluation-only perturbation of all start headings')
    p.add_argument('--video-start',type=int,default=0,choices=range(8))
    args=p.parse_args()
    fine = args.fine
    if not args.previous and args.seed:
        with np.load(args.seed) as checkpoint:
            fine = fine or checkpoint['coefficients'].shape[-3] == len(FINE_KNOTS)-1
    if fine:
        KNOTS=FINE_KNOTS
        SHAPE=(len(KNOTS)-1,4,3)
    if args.encoder and (args.left_only or args.calibration):
        p.error('the four-panel film requires a four-direction replay')
    if args.previous:
        if args.coverage and args.geometry: p.error('coverage fits use torque curves only')
        if args.coverage and not args.conditioned: p.error("extra starts require --conditioned")
        if args.trust and (not args.conditioned or args.population<12): p.error("trust fit requires a conditioned population of at least 12")
        if args.response and not args.conditioned: p.error("response fit requires --conditioned")
        fit(args)
    else:
        if not args.seed: p.error('evaluation requires --seed')
        offsets = (-.004, -.001, .001, .004) if args.calibration else (args.heading_offset,)
        starts = [(wait, yaw + offset) for offset in offsets for wait, yaw in STARTS]
        if args.calibration:
            args.left_only = True
        with np.load(args.seed) as data:
            args.phase_locked=args.phase_locked or bool(data.get('phase_locked',False))
            model=data['coefficients']
            if 'geometry' in data:
                model=np.concatenate((model,data['geometry'][:,:,None]),axis=2)
            shape=model.shape[-3:]
            if 'centers' in data:
                impulse=CatchImpulse(np.zeros((len(starts)*(2 if args.left_only else 4),*shape)),(data['centers'],model),
                                     support_radius=data.get('support_radius'))
            else:
                coeff=np.tile(model[[0,0,1,1]],(len(starts),1,1,1))
                if args.left_only: coeff=coeff[::2]
                impulse=CatchImpulse(coeff)
        replay(args.actor,args.out,starts,args.encoder,BrakeStudy(
            args.reference,True,load_brake=True,impulse=impulse,phase_locked=args.phase_locked,handoff=args.handoff),args.video_start,left_only=args.left_only)
        if impulse.bank is not None:
            np.savetxt(args.out / 'onset-distance.csv', impulse.nearest_distance,
                       delimiter=',', header='canonical_feature_distance', comments='')
            np.savetxt(args.out / 'onset-center.csv', impulse.nearest_center, fmt='%d',
                       header='left_center_index', comments='')


if __name__=='__main__':
    main()
