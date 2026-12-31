"""Select the touchdown-clock contribution using matched forward-left departures."""
import argparse
import csv
from pathlib import Path
import numpy as np
import go2_diagonal_impulse as imp
from go2_diagonal_mirror import replay
from go2_diagonal_receive_ppo import MatchedResidual
from go2_diagonal_replay_policy import load_brake


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('actor','reference','brake','alternate','out'):
        p.add_argument(key,type=Path)
    p.add_argument('--predict-slip', action='store_true')
    p.add_argument('--fixed', action='store_true')
    p.add_argument('--encoder')
    args = p.parse_args()
    def prepare(study, weights, approach):
        study.clock_mix = weights
        study.alternate_force = alternate
        if args.predict_slip:
            study.approach_only = approach
            study.slip_anchor = np.zeros((len(weights),4,2))
            study.slip_contact = np.zeros((len(weights),4),bool)
    with np.load(args.alternate) as z:
        alternate = z['best'][0]
    with np.load(args.brake) as z:
        primary = {k:z['left.'+k] for k in ('centers','coefficients','geometry','support_radius')}
    # Two references followed by five candidate clock mixtures.
    weights = np.linspace(0.,1.,5)
    approach = np.zeros(5,bool)
    if args.predict_slip:
        weights = np.r_[weights, .5, 1.]
        approach = np.r_[approach, True, True]
    if args.fixed:
        with np.load(args.out/'fit.npz') as z:
            selected = int(z['selected'])
            weights = z['weights']
            approach = z.get('approach',np.zeros(len(weights),bool))
        fixed_goals = np.tile([(x,y) for x in (.8,-.8) for y in (.35,-.35)],(len(imp.STARTS),1))
        study = load_brake(args.brake,args.reference,fixed_goals)
        prepare(study, (fixed_goals[:,0]>0.)*weights[selected], np.full(len(fixed_goals),approach[selected]))
        replay(args.actor,args.out/'fixed32',imp.STARTS,brake_study=study,encoder=args.encoder,video_start=4)
        if selected:
            with np.load(args.brake) as z:
                archive = dict(z)
            archive.update(clock_weight=weights[selected], clock_alternate=alternate, clock_predict_slip=args.predict_slip, clock_approach=approach[selected])
            np.savez_compressed(args.out/'selected.npz', **archive)
        return
    pop = len(weights)+2
    n = 8*pop*2
    plant = imp.Plant(n//2)
    actor = imp.DiagonalPolicy(args.actor)
    goals = np.tile([[.8,.35],[-.8,.35]], (n//2,1))
    rng = np.random.default_rng(64392)
    outcomes = []
    for batch in range(6):
        starts = [(w+int(rng.integers(-4,5)),h+rng.uniform(-.03,.03)) for w,h in imp.STARTS]
        study = load_brake(args.brake,args.reference,goals)
        agent = study.impulse.policy
        res = MatchedResidual(n,primary,agent,pop,0.,agent)
        study.impulse = res
        for controller in study.filters:
            controller.impulse = res
        prepare(study, np.where(goals[:,0]>0.,np.r_[0.,0.,weights][res.variant],0.), np.r_[False,False,approach][res.variant])
        study.coeff[res.control] = 0.
        replay(args.actor,args.out/'scratch',[s for s in starts for _ in range(pop)],
               plant=plant,policy=actor,brake_study=study,left_only=True,reflect_left_warmup=batch%2==0)
        with (args.out/'scratch/braking.csv').open() as f:
            rows = [[float(r[k]) for k in ('slip_mm','max_cycle_net_deg','final_distance_cm','peak_distance_cm','stand_ok')] for r in csv.DictReader(f)]
        outcomes.extend(np.reshape(rows,(8,pop,2,5))[:,:,0])
        print('completed left batch',batch+1,flush=True)
    m = np.array(outcomes)
    cap = m[:,:2,2:4].min(1)
    trial = m[:,2:]
    eligible = (trial[:,:,2:4] <= cap[:,None]).all(2) & (trial[:,:,1]<=.25) & (trial[:,:,4]>0.)
    ok = eligible & (trial[:,:,0]<=10.)
    train = np.arange(len(m))<32
    def rank(j):
        preserved = ((~ok[:,0] | ok[:,j]) & (~eligible[:,0] | eligible[:,j]))[train].all()
        return (preserved, ok[train,j].sum(), eligible[train,j].sum(), -j)
    best = max(range(len(weights)),key=rank)
    with (args.out/'left.csv').open('w') as f:
        writer = csv.writer(f)
        writer.writerow(('split','mix','approach_only','pass','eligible','lost_pass','lost_eligible','median_slip_mm','chosen_on_train'))
        for label,keep in [('train',train),('held',~train)]:
            for j,weight in enumerate(weights):
                writer.writerow((label,weight,approach[j],ok[keep,j].sum(),eligible[keep,j].sum(),
                                 (ok[keep,0]&~ok[keep,j]).sum(),(eligible[keep,0]&~eligible[keep,j]).sum(),
                                 np.median(trial[keep,j,0]),j==best))
    selected = best if (ok[~train,best].sum()>ok[~train,0].sum() and
                         (~ok[~train,0]|ok[~train,best]).all() and (~eligible[~train,0]|eligible[~train,best]).all()) else 0
    np.savez_compressed(args.out/'fit.npz',metrics=m,weights=weights,approach=approach,chosen=best,selected=selected)



if __name__ == '__main__':
    main()
