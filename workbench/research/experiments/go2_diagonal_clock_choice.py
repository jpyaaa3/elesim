"""Choose between request-timed and touchdown-timed braking using witnessed left stops."""
import argparse
import csv
from pathlib import Path

import numpy as np

from go2_diagonal_pad_impulse_fit import PadPulse


def fit_tree(x,benefit,depth,min_leaf=5):
    nodes=[]
    def branch(ids,remaining):
        node=len(nodes);nodes.append([-1,0.,-1,-1,float(benefit[ids].mean())])
        if remaining==0 or len(ids)<2*min_leaf:return node
        best=None
        for feature in range(x.shape[1]):
            order=ids[np.argsort(x[ids,feature],kind='stable')]
            v=x[order,feature];cum=np.cumsum(benefit[order]);n=len(ids)
            split=np.arange(min_leaf,n-min_leaf+1)
            split=split[v[split-1]<v[split]]
            if len(split)==0:continue
            score=cum[split-1]**2/split+(cum[-1]-cum[split-1])**2/(n-split)
            k=score.argmax();gain=score[k]-cum[-1]**2/n
            if gain>1.e-8 and (best is None or gain>best[0]):
                cut=split[k];best=(gain,feature,.5*(v[cut]+v[cut-1]),order[:cut],order[cut:])
        if best is not None:
            _,feature,threshold,left,right=best
            nodes[node][:4]=[feature,threshold,branch(left,remaining-1),branch(right,remaining-1)]
        return node
    branch(np.arange(len(x)),depth)
    return np.array(nodes)


def predict(tree,x):
    rows=np.zeros(len(x),int)
    while True:
        nodes=tree[rows];split=nodes[:,0]>=0
        if not split.any():break
        n=nodes[split]
        val=x[np.flatnonzero(split),n[:,0].astype(int)]
        rows[split]=np.where(val<=n[:,1],n[:,2],n[:,3]).astype(int)
    return tree[rows,4]


class SelectPulse(PadPulse):
    def select_clock(self,plant,ids,q,dq):
        if not len(ids):return
        from scipy.spatial.transform import Rotation
        side=np.sign(self.goal[ids,1])
        order=np.where(side[:,None]<0,[1,0,3,2],[0,1,2,3])
        row=np.arange(len(ids))[:,None]
        load=self.log['load'][-1][ids][row,order]
        feet=self.log['feet'][-1][ids]
        rpy=self.log['rpy'][-1][ids];angle=Rotation.from_euler('xyz',rpy)
        local=self.log['local'][-1][ids][row,order]
        velocity=plant.robot.get_links_vel()[:,self.foot_links].cpu().numpy()[ids]
        speed=np.einsum('nji,nfj->nfi',angle.as_matrix(),velocity)[row,order]
        body=self.log['vel'][-1][ids]
        features=np.column_stack((load,load.sum(1),feet[:,:,2][row,order],
            local[:,:,0],local[:,:,1]*side[:,None],speed[:,:,0],speed[:,:,1]*side[:,None],
            speed[:,:,2],rpy[:,0]*side,rpy[:,1],body[:,0],body[:,1]*side,body[:,2]))
        self.features[ids]=features
        alt=(predict(self.choice_tree,features)>self.choice_margin) if self.choice_tree is not None else self.labels[ids]==3
        alt&=self.goal[ids,0]>0.
        self.contact_clock[ids]=alt
        self.coeff[ids[alt]]=self.alternate
        if self.labels is not None:
            # Two physical reference lanes use the demonstrated table and the zero table.
            reference=ids[self.labels[ids]<2]
            self.coeff[reference]=0.


def configure(controller,alternate,tree=None,margin=0.,labels=None):
    n=len(controller.coeff)
    controller.features=np.zeros((n,34))
    controller.alternate=alternate
    controller.choice_tree=tree
    controller.choice_margin=margin
    controller.labels=labels


def main():
    import go2_diagonal_impulse as imp
    from go2_diagonal_mirror import replay
    from go2_diagonal_receive_ppo import MatchedResidual
    from go2_diagonal_replay_policy import load_brake
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('actor','reference','brake','alternate','out'):p.add_argument(key,type=Path)
    p.add_argument('--batches',type=int,default=8)
    a=p.parse_args()
    with np.load(a.brake) as z:archive=dict(z)
    primary={k:archive['left.'+k] for k in ('centers','coefficients','geometry','support_radius')}
    with np.load(a.alternate) as z:alt=z['best'][0]
    rng=np.random.default_rng(48180)
    starts_per_batch=16;pop=4
    n=starts_per_batch*pop*2
    plant=imp.Plant(n//2);actor=imp.DiagonalPolicy(a.actor)
    goals=np.tile([(.8,.35),(-.8,.35)],(n//2,1))
    xx=[];mm=[];a.out.mkdir(parents=True,exist_ok=True)
    for b in range(a.batches):
        starts=[(w+int(rng.choice([-3,-2,-1,0,1,2,3])),h+rng.uniform(-.025,.025))
                for w,h in imp.STARTS*2]
        controller=load_brake(a.brake,a.reference,goals,adaptive_controller=SelectPulse)
        agent=controller.impulse.policy
        res=MatchedResidual(n,primary,agent,pop,0.,agent)
        controller.impulse=res
        # The parent uses the same residual in the two direction-specific leg filters.
        for inner in controller.filters:inner.impulse=res
        configure(controller,alt,labels=res.variant)
        replay(a.actor,a.out/'scratch',[s for s in starts for _ in range(pop)],
               plant=plant,policy=actor,brake_study=controller,left_only=True,reflect_left_warmup=b%2==0)
        features=controller.features.reshape(starts_per_batch,pop,2,-1)
        np.testing.assert_array_equal(features[:,0],features[:,-1])
        xx.extend(features[:,0,0])
        with (a.out/'scratch/braking.csv').open() as f:
            ms=[[float(r[k]) for k in ('slip_mm','max_cycle_net_deg','final_distance_cm','peak_distance_cm','stand_ok')] for r in csv.DictReader(f)]
        mm.extend(np.reshape(ms,(starts_per_batch,pop,2,5))[:,:,0])
        print('left paired timing batch',b+1,'/',a.batches,flush=True)
    x=np.array(xx);m=np.array(mm);ratio=m[:,2:,2:4]/m[:,:2,2:4].min(1)[:,None]
    eligible=(ratio<=1).all(2)&(m[:,2:,4]>0)&(m[:,2:,1]<=.25)
    ok=eligible&(m[:,2:,0]<=10)
    utility=2.*ok+1.25*eligible-.10*np.minimum(4.,m[:,2:,0]/10.)-.20*np.maximum(ratio-1.,0.).sum(2)
    benefit=utility[:,1]-utility[:,0];batch=np.arange(len(x))//starts_per_batch
    train=batch<a.batches-2;test=~train
    best=None
    for depth in (0,1,2,3):
        for margin in (0.,.10,.25):
            preds=np.zeros(len(x),int)
            for b in range(a.batches-2):
                keep=train&(batch!=b);held=batch==b
                preds[held]=predict(fit_tree(x[keep],benefit[keep],depth),x[held])>margin if depth else 0
            idx=np.flatnonzero(train);policy=preds[idx]
            rank=(ok[idx,policy].sum(),eligible[idx,policy].sum(),utility[idx,policy].sum(),-depth)
            if best is None or rank>best[0]:best=(rank,depth,margin)
    _,depth,margin=best
    tree=fit_tree(x[train],benefit[train],depth) if depth else np.array([[-1,0.,-1,-1,0.]])
    pred=(predict(tree,x)>margin).astype(int);ids=np.flatnonzero(test)
    # Deployment requires an independent gain in passes without sacrificing
    # distance, yaw or Stand eligibility on the reserved left departures.
    selected=(ok[ids,pred[ids]].sum()>ok[ids,0].sum() and
              eligible[ids,pred[ids]].sum()>=eligible[ids,0].sum())
    if selected:archive.update(clock_tree=tree,clock_margin=margin,clock_alternate=alt)
    np.savez_compressed(a.out/'brake.npz',**archive)
    np.savez_compressed(a.out/'selection.npz',x=x,metrics=m,passes=ok,eligible=eligible,tree=tree,
                        predicted=pred,test=test,selected=selected,margin=margin)
    print('reserved left base / rule / oracle',ok[ids,0].sum(),ok[ids,pred[ids]].sum(),
          ok[ids].any(1).sum(),'adopt rule',selected,flush=True)


if __name__=='__main__':
    main()
