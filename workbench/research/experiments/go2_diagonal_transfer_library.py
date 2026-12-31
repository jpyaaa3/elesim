"""Select a left-trained braking curve from measured relative outcomes at nearby left stops."""
import argparse
from pathlib import Path

import numpy as np

import go2_diagonal_impulse as imp
from go2_diagonal_mirror import replay
from go2_diagonal_stop import BrakeStudy


def assemble(primary, warm):
    def curves(bank):
        return np.concatenate((bank['coefficients'],bank['geometry'][:,:,None]),axis=2)
    teachers=np.concatenate((curves(primary),curves(warm)))
    return np.concatenate((np.zeros_like(teachers[:1]),teachers))


def pick(point,x,outcomes,k,tail):
    dist=np.linalg.norm(x-point,axis=1)
    near=np.argsort(dist)[:k]
    w=1/np.maximum(dist[near],1.e-5)**2
    weights=w/w.sum()
    v=outcomes[near]
    typical=np.einsum('n,njk->jk',weights,v)
    upper=typical+tail*np.sqrt(np.einsum('n,njk->jk',weights,(v-typical)**2))
    # Distance is relative to unmodified braking in each training condition.
    rank=np.maximum(upper[:,0],upper[:,1])+8*np.maximum(upper[:,2:4]-1,0).sum(1)+6*upper[:,4]
    return rank.argmin()


def train(args,primary,warm):
    rng=np.random.default_rng(46719)
    curves=assemble(primary,warm)
    pop=len(curves)
    plant=imp.Plant(8*pop)
    actor=imp.DiagonalPolicy(args.actor)
    X=[];Y=[]
    for batch in range(args.batches):
        # Cover both contact sequences and perturb the leftward starts within
        # each of the eight original neighborhoods. No rightward trials here.
        starts=[(w+int(rng.choice([-1,0,0,0,1])),h+rng.uniform(-.007,.007)) for w,h in imp.STARTS]
        lanes=[start for start in starts for _ in curves]
        coef=np.tile(curves,(8,1,1,1,1)).reshape(len(lanes)*2,9,4,3)
        study=imp.FitStudy(args.reference,coef,np.tile([10.,.25,12.,12.],(len(coef),1)))
        replay(args.actor,args.out/'scratch',lanes,brake_study=study,left_only=True,
               reflect_left_warmup=batch%2==0,plant=plant,policy=actor)
        m=study.metrics.reshape(8,pop,2,5)
        normalized=m.copy()
        normalized[:,:,:,0]/=10.
        normalized[:,:,:,1]/=.25
        normalized[:,:,:,2:4]/=m[:,:1,:,2:4]
        normalized[:,:,:,4]=1.-m[:,:,:,4]
        X.extend(study.impulse.onset.reshape(8,pop,2,28)[:,0])
        Y.extend(normalized)
        print('left batch',batch+1,'oracle passes',((normalized[:,:,:,:4]<=1).all(3)&
              (normalized[:,:,:,4]==0)).any(1).sum(),'/16',flush=True)
    x=np.asarray(X);y=np.asarray(Y)
    # Hold out an entire perturbation batch when choosing the selector.
    settings=[]
    for d in (0,1):
        best=None
        for k in (1,3,6,12):
            for tail in (0,.5,1):
                predictions=[]
                for i in range(len(x)):
                    train=np.arange(len(x))//8!=i//8
                    j=pick(x[i,d],x[train,d],y[train,:,d],k,tail)
                    predictions.append(y[i,j,d])
                v=np.array(predictions)
                ok=(v[:,:4]<=1).all(1)&(v[:,4]==0)
                rank=(int(ok.sum()),int(((v[:,2:4]<=1).all(1)&(v[:,4]==0)).sum()),
                      -np.maximum(v[:,0],v[:,1]).mean())
                if best is None or rank>best[0]:best=(rank,k,tail)
        settings.append(best[1:])
        print('held out left',d,best,flush=True)
    np.savez_compressed(args.out/'library.npz',centers=x,outcomes=y,settings=settings,curves=curves)


class Library(imp.CatchImpulse):
    def __init__(self,primary,bank):
        curves=np.concatenate((primary['coefficients'],primary['geometry'][:,:,None]),axis=2)
        super().__init__(np.zeros((32,*curves.shape[-3:])),(primary['centers'],curves),
                         primary['support_radius'])
        self.library=bank

    def observe(self,t,q,dq,load,goal):
        super().observe(t,q,dq,load,goal)
        for i in np.flatnonzero(t==0):
            d=int(goal[i,0]<0)
            if self.nearest_distance[i]<=self.support_radius[self.nearest_center[i],d]:continue
            a=self.library
            k,tail=a['settings'][d]
            j=pick(self.onset[i],a['centers'][:,d],a['outcomes'][:,:,d],int(k),tail)
            self.coefficients[i]=a['curves'][j,d]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('actor','reference','primary','source','out'):p.add_argument(key,type=Path)
    p.add_argument('--fit',action='store_true')
    p.add_argument('--batches',type=int,default=8)
    args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    imp.KNOTS=imp.FINE_KNOTS
    with np.load(args.primary) as src:primary=dict(src)
    with np.load(args.source) as src:source=dict(src)
    if args.fit:
        train(args,primary,source)
    else:
        replay(args.actor,args.out,imp.STARTS,brake_study=BrakeStudy(
            args.reference,True,load_brake=True,impulse=Library(primary,source)))


if __name__=='__main__':
    main()
