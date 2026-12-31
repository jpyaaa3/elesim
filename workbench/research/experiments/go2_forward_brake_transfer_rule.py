"""Select a bounded load-transfer correction using measurements before the second catch."""
import json
from functools import lru_cache
import numpy as np

TRIGGER=40
NAMES=('roll','pitch','roll rate','pitch rate','forward speed','side speed','vertical speed',
       'FL load','FR load','RL load','RR load','FL height','FR height','RL height','RR height',
       'FL side velocity','FR side velocity','RL side velocity','RR side velocity',
       'FL forward velocity','FR forward velocity','RL forward velocity','RR forward velocity')


def measurement(brake,feet,vel,axis,side,loads,body,ang,roll,pitch):
    return np.column_stack((roll,pitch,(ang[:,:2]*axis).sum(1),(ang[:,:2]*side).sum(1),
        (body[:,7:9]*axis).sum(1),(body[:,7:9]*side).sum(1),body[:,9],loads,feet[:,:,2],
        (vel[:,:,:2]*side[:,None]).sum(2),(vel[:,:,:2]*axis[:,None]).sum(2)))


def select(rule,x):
    out=np.zeros((len(x),8))
    def visit(node,ids):
        if 'action' in node:
            out[ids]=node['action']
            return
        low=x[ids,node['feature']]<=node['threshold']
        visit(node['low'],ids[low]);visit(node['high'],ids[~low])
    visit(rule,np.arange(len(x)))
    return out


def effort(brake,t,feet,vel,axis,side,loads,body,ang,roll,pitch):
    from go2_flat_ab import JOINT_ORDER
    if round(t*100)<TRIGGER:return 0.
    if round(t*100)==TRIGGER:
        brake.transfer_observation=measurement(brake,feet,vel,axis,side,loads,body,ang,roll,pitch)
        if getattr(brake,'transfer_rule',None) is not None:
            brake.transfer_action=select(brake.transfer_rule,brake.transfer_observation)
    a=brake.transfer_action
    x=np.clip((t-.40)/.04,0.,1.)
    early=x*x*(3-2*x)*np.exp(-.5*((t-.475)/.064)**2)
    catch=np.exp(-.5*((t-.565)/.082)**2)*x
    settling=np.clip((t-.68)/.20,0,1)
    first=brake.first[:,:2]
    out=np.zeros((len(a),4,3))
    out[:,:2,0]=first*a[:,0,None]*early+(~first)*a[:,1,None]*catch
    out[:,:2,1]=first*(a[:,2,None]*early+a[:,6,None]*settling)+(~first)*a[:,3,None]*catch
    out[:,:2,2]=first*(a[:,4,None]*early+a[:,7,None]*settling)+(~first)*a[:,5,None]*catch
    return out.reshape(-1,12)[:,JOINT_ORDER]


def tree(x,actions,cost,min_leaf=12):
    # Scores favour one law covering a substantial range of physical states.
    # Retain a simpler rule when it provides equivalent physical margins.
    thresholds=[np.unique(np.quantile(x[:,j],[.15,.30,.45,.60,.75,.88])) for j in range(x.shape[1])]
    splits=[(j,t,x[:,j]<=t) for j,ts in enumerate(thresholds) for t in ts]
    def metric(values,leaves):
        return (np.count_nonzero(values>1),round(values.max(),3),
                np.maximum(values-.90,0).sum()+.015*leaves)
    @lru_cache(maxsize=None)
    def solve(key,depth):
        ids=np.frombuffer(key,dtype=np.int32)
        local=cost[:,ids]
        counts=(local>1).sum(1)
        maxv=np.round(local.max(1),3)
        margin=np.maximum(local-.90,0).sum(1)
        idx=np.lexsort((margin,maxv,counts))[0]
        scores=local[idx];node={'action':actions[idx].tolist()};leaves=1
        best=metric(scores,leaves)
        if depth:
            for j,t,mask in splits:
                low=mask[ids]
                if min(low.sum(),len(low)-low.sum())<min_leaf:continue
                a,v,na=solve(ids[low].tobytes(),depth-1)
                b,w,nb=solve(ids[~low].tobytes(),depth-1)
                yy=np.empty(len(ids));yy[low]=v;yy[~low]=w
                trial=metric(yy,na+nb)
                if trial<best:
                    node=dict(feature=j,quantity=NAMES[j],threshold=float(t),low=a,high=b)
                    scores=yy;leaves=na+nb;best=trial
        return node,scores,leaves
    return solve(np.arange(len(x),dtype=np.int32).tobytes(),2)


def fit(out,parent,cfgs,rounds):
    from go2_forward_brake_fit import replay
    rng=np.random.default_rng(291)
    n=len(cfgs);c=len(parent.h)//n
    base=np.r_[cfgs[0]['two_catch'],cfgs[0]['catch_shape'],cfgs[0]['joint_tracking']]
    actions=[];scores=[];elite=np.zeros((1,8))
    for gen in range(rounds):
        samples=elite[rng.integers(len(elite),size=n)].copy()
        samples+=rng.normal(size=samples.shape)*[.12,.25,.45,.09,.65][gen%5]
        samples=np.clip(samples,-2.5,2.5)
        if gen==0:samples[0]=0
        parent.study_transfer=np.repeat(samples,c,axis=0)
        m=replay(parent,np.tile(base,(n,1)))
        val=100*m[:,:,2]+3*(1-m[:,:,1])
        actions.extend(samples);scores.extend(val)
        policies=np.array(actions);cost=np.array(scores)
        sensory=parent.study_obs[:c]
        model,selected,count=tree(sensory,policies,cost,min_leaf=max(10,c//14))
        (out/'rule.json').write_text(json.dumps(model,indent=2))
        # Seed later proposals with branches covering difficult measured states.
        picked=select(model,sensory)
        elite=np.unique(picked,axis=0)
        best=cost.min(0)
        print('Load transfer',gen,'rule pass',int((selected<=1).sum()),'of',c,'max cm',selected.max(),
              'leaves',count,'available',int((best<=1).sum()),flush=True)
        np.savez_compressed(out/'training.npz',actions=policies,cost=cost,observed=sensory)
