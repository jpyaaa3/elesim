"""Learn a single canonical capture schedule from paired left-only physical trials."""
import argparse
import csv
from pathlib import Path
import numpy as np
from go2_diagonal_cts_capture import CTSCapture
from go2_diagonal_select_brake import calibrate_rules, select_capture
import go2_diagonal_impulse as imp
from go2_diagonal_mirror import replay


def profiles():
    rng=np.random.default_rng(919)
    # Include gait-preserving, neutral, and reversing CTS commands during the
    # incoming diagonal's stance. All choices share the same physical limits.
    result=[[0,0,0,0],[.65,.08,.052,.4],[1.25,.12,.018,1.4]]
    for _ in range(27):
        result.append([rng.uniform(-.6,1.6),rng.choice([.02,.04,.06,.08,.10,.12]),
                       rng.uniform(-.02,.08),rng.uniform(-.65,1.6)])
    return np.asarray(result)


class ScheduledCapture(CTSCapture):
    def __init__(self,reference,pulse,settings,archive=None):
        super().__init__(reference,pulse,settings,True)
        self.archive=archive

    def select_setting(self,point,direction):
        a=self.archive
        k,margin,tail=a['rule'][direction]
        index=select_capture(point,a['centers'][:,direction],a['metrics'][:,:,direction],
                      int(k),margin,tail)
        return a['profiles'][index]


def pulse(model,n):
    curves=np.concatenate((model['coefficients'],model['geometry'][:,:,None]),axis=2)
    return imp.CatchImpulse(np.zeros((n,*curves.shape[-3:])),(model['centers'],curves),model['support_radius'])


def fit(args,model):
    gains=profiles()
    groups=8
    pop=len(gains)
    plant=imp.Plant(groups*pop)
    actor=imp.DiagonalPolicy(args.actor)
    rng=np.random.default_rng(1661)
    centers=[];metrics=[]
    args.out.mkdir(parents=True,exist_ok=True)
    for batch in range(args.batches):
        starts=list(zip(rng.integers(83,108,groups).tolist(),rng.uniform(-.075,.075,groups).tolist()))
        lanes=[s for s in starts for _ in gains]
        duration=rng.choice([300,300,300,300,292,296,304,308],groups)
        settings=np.tile(np.repeat(gains,2,axis=0),(groups,1))
        study=CTSCapture(args.reference,pulse(model,len(settings)),settings,True)
        replay(args.actor,args.out/'scratch',lanes,brake_study=study,left_only=True,
               plant=plant,policy=actor,walk_ticks=np.repeat(duration,pop))
        centers.extend(study.onset.reshape(groups,pop,2,-1)[:,0])
        with (args.out/'scratch'/'braking.csv').open() as f:rows=list(csv.DictReader(f))
        fields=('slip_mm','max_cycle_net_deg','final_distance_cm','peak_distance_cm','stand_ok')
        metrics.extend(np.array([[float(r[k]) for k in fields] for r in rows]).reshape(groups,pop,2,5))
        print('left calibration starts',len(centers),flush=True)
    x=np.stack(centers);m=np.stack(metrics)
    rules=calibrate_rules(x,m)
    np.savez_compressed(args.out/'capture.npz',profiles=gains,centers=x,metrics=m,rule=rules)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('actor','reference','out','seed'):p.add_argument(key,type=Path)
    p.add_argument('--bank',type=Path)
    p.add_argument('--batches',type=int,default=8)
    p.add_argument('--encoder')
    p.add_argument('--video-start',type=int,default=5)
    args=p.parse_args()
    imp.KNOTS=imp.FINE_KNOTS
    with np.load(args.seed) as src:model=dict(src)
    if not args.bank:
        fit(args,model)
        return
    with np.load(args.bank) as src:archive=dict(src)
    study=ScheduledCapture(args.reference,pulse(model,32),np.zeros((32,4)),archive)
    replay(args.actor,args.out,imp.STARTS,args.encoder,study,args.video_start)
    np.savetxt(args.out/'applied-settings.csv',np.column_stack((study.active,study.settings)),
               header='active,gain_x,min_transfer_s,capture_s,gain_y',delimiter=',',comments='')


if __name__=='__main__':
    main()
