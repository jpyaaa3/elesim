"""Fit a bounded brake adjustment from proprioception at the request instant."""
import json
import numpy as np
from scipy.spatial.transform import Rotation

# Changes to timing, landing locations, body height and stance forces. All
# offsets are applied once; the two physical load-transfer events still gate the brake.
INDEX=np.array([1,2,3,4,7,8,14,19,20,23,24,30,31,32,33,34,39,40])
UNIT=np.array([.02,.023,.023,.012,.009,.015,.018,.018,.018,.013,.015,.015,.013,4.,.09,.09,.09,.09])


def features(q,dq,body,heading,feet,vel,load):
    axis=np.column_stack((np.cos(heading),np.sin(heading)))
    side=axis[:,::-1]*[-1.,1.]
    rel=feet-body[:,None,:3]
    r=Rotation.from_quat(body[:,[4,5,6,3]]).as_euler('xyz')
    return np.column_stack((q,dq,body[:,2],r[:,:2],np.sum(body[:,7:9]*axis,axis=1),
        np.sum(body[:,7:9]*side,axis=1),body[:,9],(rel[:,:,:2]*axis[:,None]).sum(2),
        (rel[:,:,:2]*side[:,None]).sum(2),rel[:,:,2],(vel[:,:,:2]*axis[:,None]).sum(2),
        (vel[:,:,:2]*side[:,None]).sum(2),vel[:,:,2],load))


def basis(model,x):
    normalized=np.clip((x-model['mean'])/model['scale'],-4,4)
    z=np.clip(normalized@model['projection'],-2.5,2.5)
    return np.column_stack((np.ones(len(x)),z))


def apply(model,x,settings,shape):
    parameters=np.column_stack((settings,shape))
    offset=np.clip(basis(model,x)@model['gain'],-1.5,1.5)
    parameters[:,INDEX]+=offset*UNIT
    return parameters[:,:19],parameters[:,19:]


def fit(out,parent,cfgs,rounds):
    from go2_forward_brake_fit import replay
    rng=np.random.default_rng(482)
    n=len(cfgs)
    body,old,feet,load,_=parent.initial_samples
    parent.plant.scene.reset(parent.checkpoint)
    q,dq=parent.plant.joints()
    c=len(body)//n
    x=features(q[:c],dq[:c],body[:c],parent.h[:c],feet[:c],(feet[:c]-old[:c])/.01,load[:c])
    mean=x.mean(0)
    scale=np.maximum(x.std(0),.001)
    _,sing,v=np.linalg.svd((x-mean)/scale,full_matrices=False)
    dim=min(5,c-1)
    model=dict(mean=mean,scale=scale,projection=v[:dim].T*np.sqrt(c)/sing[:dim])
    z=basis(model,x);K=np.zeros((z.shape[1],len(INDEX)))
    base=np.r_[cfgs[0]['two_catch'],cfgs[0]['catch_shape']]
    if getattr(parent,'joint_reference',None) is not None:
        base=np.r_[base,cfgs[0]['joint_tracking']]
    proposals=[]
    for iteration in range(rounds):
        spread=(.07,.035,.12,.055,.095)[iteration%5]
        center=z@K
        delta=rng.normal(size=(n,c,len(INDEX)))*spread
        offsets=np.clip(center+delta,-1.5,1.5)
        gains=[K,*proposals]
        for i,k in enumerate(gains):offsets[i]=np.clip(z@k,-1.5,1.5)
        pars=np.broadcast_to(base,(n,c,len(base))).copy()
        pars[:,:,INDEX]+=offsets*UNIT
        m,d=replay(parent,pars,profiles=True)
        # Each score measures the peak across every physics sample within a
        # tenth of a second. The held endpoint has its own distance check.
        slip=np.linalg.norm(d,axis=-1).reshape(n,c,22,10,4).max(3)*100
        peak=100*m[:,:,2]
        cost=peak+.04*peak.mean(1,keepdims=True)+40*np.maximum(abs(m[:,:,3])-.045,0)+2*(~m[:,:,1].astype(bool))+.02*np.minimum(m[:,:,8],30)
        loss=np.max(cost,axis=1)+.4*np.quantile(cost,.9,axis=1)+.25*np.mean(cost,axis=1)
        i=np.argmin(loss[:len(gains)])
        K=gains[i];model['gain']=K
        np.savez_compressed(out/'adapter.npz',**model)
        print('Adapter',iteration,'max cm',peak[i].max(),'pass',((peak[i]<=1)&(m[i,:,1]>0)).sum(),'of',c,'held',m[i,:,4].sum(),flush=True)
        np.savez_compressed(out/f'adapt-{iteration:02}.npz',metrics=m[:len(gains)],loss=loss[:len(gains)])
        dy=[];jac=[];weight=[]
        for case in range(c):
            mask=slip[i,case]>.63
            values=np.column_stack((slip[:,case,mask],100*m[:,case,3],np.minimum(m[:,case,8],30)*.07))
            diff=offsets[:,case]-offsets[i,case]
            valid=m[:,case,8]<30
            if valid.sum()<len(INDEX)+3:valid=np.ones(n,bool)
            dx=diff[valid]
            G=np.linalg.solve(dx.T@dx+np.eye(len(INDEX))*(spread**2),dx.T)@(values[valid]-values[i]).T.T
            J=np.einsum('p,qd->qpd',z[case],G.T).reshape(len(values[i]),-1)
            jac.extend(J)
            residual=np.maximum(values[i,:-2]-.78,0)
            dy.extend(np.r_[-residual,-np.sign(values[i,-2])*max(abs(values[i,-2])-3.75,0),-values[i,-1]])
            weight.extend(np.r_[.05+6*residual**2,.19,.3])
        w=np.asarray(weight);J=np.asarray(jac)*w[:,None];y=np.asarray(dy)*w
        update=np.linalg.solve(J.T@J+np.eye(K.size)*.40,J.T@y).reshape(K.shape)
        update*=min(1.,2*spread/max(np.max(np.abs(z@update)),1e-6))
        proposals=[K+s*update for s in (.3,.7,1.2,2.,3.)]
        # A second proposal uses only physically replayed improving moves.
        local=np.argmin(cost,axis=0)
        target=offsets[local,np.arange(c)]-z@K
        move=np.linalg.solve(z.T@z+np.eye(z.shape[1])*2.,z.T@target)
        proposals.extend(K+s*move for s in (.35,.8,1.4))
