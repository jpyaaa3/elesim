"""Condition the left-trained capture rule on whole-body momentum at the request."""
import argparse
from pathlib import Path
import numpy as np
import go2_diagonal_impulse as imp
from go2_diagonal_capture_bank import pulse
from go2_diagonal_select_brake import calibrate_rules, select_capture
from go2_diagonal_cts_capture import CTSCapture
from go2_diagonal_mirror import replay
from go2_cts_batch import foot_sample


class MomentumCapture(CTSCapture):
    def __init__(self,reference,policy,n,archive):
        super().__init__(reference,policy,np.zeros((n,4)),True)
        self.archive=archive
        self.extra=np.zeros((n,16))
        self.old_vel=np.zeros((n,3))
        self.slow_vel=np.zeros((n,3))

    def cts_brake_command(self,command,age,vel,omega,heading_error,plant):
        rows=np.flatnonzero(age==0)
        if len(rows):
            pos,_,inv,_,_=plant.state()
            feet,load=foot_sample(plant.robot,plant.scene.entities[0],plant.feet)
            body=np.einsum('nij,nfj->nfi',inv.as_matrix(),feet-pos[:,None])
            for i in rows:
                s=np.sign(self.goal[i,1])
                xy=body[i,:,:2]*[1,s]
                if s<0:xy=xy[[1,0,3,2]]
                cop=(load[i,:,None]*body[i,:,:2]).sum(0)/max(1.,load[i].sum())
                self.extra[i]=np.r_[.45*vel[i,:2]*[1,s],
                    1.2*(vel[i,:2]-self.old_vel[i,:2])*[1,s],
                    .9*(vel[i,:2]-self.slow_vel[i,:2])*[1,s],
                    .4*cop*[1,s],.8*xy.ravel()]
        super().cts_brake_command(command,age,vel,omega,heading_error,plant)
        self.old_vel=vel.copy()
        self.slow_vel=.75*self.slow_vel+.25*vel

    def detect(self,entry,q,dq,load):
        # Bind the lane's features to this request before the superclass fixes
        # its capture parameters and first loaded diagonal.
        for i in entry:
            self.current_lane=i
            super().detect(np.array([i]),q,dq,load)

    def select_setting(self,point,direction):
        a=self.archive
        if a is None:return np.zeros(4)
        k,margin,tail,gain=a['momentum_rule'][direction]
        x=np.r_[point,gain*self.extra[self.current_lane]]
        bank=np.column_stack((a['centers'][:,direction],gain*a['extra'][:,direction]))
        ix=select_capture(x,bank,a['metrics'][:,:,direction],int(k),margin,tail,distance_only=bool(a.get('distance_only',False)))
        profiles=a['profiles']
        return profiles[ix,direction] if profiles.ndim==3 else profiles[ix]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('actor','reference','out','seed','bank'):p.add_argument(key,type=Path)
    p.add_argument('--measure',action='store_true')
    p.add_argument('--encoder')
    p.add_argument('--video-start',type=int,default=5)
    args=p.parse_args()
    imp.KNOTS=imp.FINE_KNOTS
    with np.load(args.seed) as src:model=dict(src)
    with np.load(args.bank) as src:a=dict(src)
    if not args.measure:
        study=MomentumCapture(args.reference,pulse(model,32),32,a)
        replay(args.actor,args.out,imp.STARTS,args.encoder,study,args.video_start)
        return
    rng=np.random.default_rng(1661)
    starts=[];ticks=[]
    n=len(a['centers'])
    for _ in range(n//8):
        starts.extend(zip(rng.integers(83,108,8).tolist(),rng.uniform(-.075,.075,8).tolist()))
        ticks.extend(rng.choice([300,300,300,300,292,296,304,308],8))
    study=MomentumCapture(args.reference,pulse(model,2*n),2*n,None)
    replay(args.actor,args.out/'scratch',starts,brake_study=study,left_only=True,walk_ticks=ticks)
    np.testing.assert_allclose(study.onset.reshape(n,2,-1),a['centers'],rtol=0,atol=1.e-5)
    a['extra']=study.extra.reshape(n,2,-1)
    rules=calibrate_rules(a['centers'],a['metrics'],a['extra'])
    np.savez_compressed(args.out/'momentum.npz',**a,momentum_rule=rules)


if __name__=='__main__':
    main()
