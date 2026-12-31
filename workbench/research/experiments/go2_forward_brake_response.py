"""Identify the bounded joint-torque response during actual diagonal brake contacts."""
import numpy as np
from scipy.spatial.transform import Rotation

PERIOD=4
# Positions, orientation and rates use the requested travel frame.
def observe(brake,body,q,dq,feet,loads,ang):
    h=brake.h
    axis=np.column_stack((np.cos(h),np.sin(h)))
    side=axis[:,::-1]*[-1,1]
    r=Rotation.from_quat(body[:,[4,5,6,3]]).as_euler('xyz')
    r[:,2]=np.arctan2(np.sin(r[:,2]-h),np.cos(r[:,2]-h))
    xy=body[:,:2]-brake.origin[:,:2]
    contact=loads>1
    if not hasattr(brake,'response_anchor'):
        brake.response_anchor=feet.copy()
        brake.response_contact=contact.copy()
    reset=~contact|~brake.response_contact
    brake.response_anchor[reset]=feet[reset]
    brake.response_contact=contact.copy()
    dx=feet[:,:,:2]-brake.response_anchor[:,:,:2]
    body_local=np.column_stack(((xy*axis).sum(1),(xy*side).sum(1),body[:,2],r,
        (body[:,7:9]*axis).sum(1),(body[:,7:9]*side).sum(1),body[:,9],
        (ang[:,:2]*axis).sum(1),(ang[:,:2]*side).sum(1),ang[:,2]))
    foot=np.stack(((dx*axis[:,None]).sum(2),(dx*side[:,None]).sum(2)),axis=-1)
    return np.column_stack((body_local,q,dq,foot.reshape(-1,8),np.clip(loads,0,200)))


def effort(brake,t,body,q,dq,feet,loads,ang):
    step=round(t*100)
    x=observe(brake,body,q,dq,feet,loads,ang)
    identifying=getattr(brake,'response_identification',False)
    period=brake.response_period if identifying else int(brake.response_model.get('ticks',PERIOD))
    if step%period==0:
        k=step//period
        if identifying:
            if k==0:
                brake.response_x=[];brake.response_u=[]
                brake.response_rng=np.random.default_rng(811)
            u=brake.response_rng.normal(size=q.shape)*brake.excitation[:,None]
            brake.response_x.append(x.copy())
            brake.response_u.append(u.copy())
        else:
            u=feedback(brake.response_model,brake.response_settings,k,x,loads)
        brake.response_action=u
    if getattr(brake,'parent_response',None) is not None:
        parent_period=int(brake.parent_response.get('ticks',PERIOD))
        if step%parent_period==0:
            brake.parent_action=feedback(brake.parent_response,brake.parent_settings,step//parent_period,x,loads)
        return brake.response_action+brake.parent_action
    return brake.response_action


def feedback(model,settings,k,x,loads):
    k=min(k,len(model['target'])-1)
    dx=np.clip((x-model['target'][k])/model['scale'],-5,5)
    if settings.shape[1]==4:
        variant=settings[:,3].astype(int)
        u=np.einsum('nij,nj->ni',model['gains'][variant,k],dx)
        u+=settings[:,1,None]*model['feeds'][variant,k]
    else:
        u=dx@model['K'][k].T+settings[:,1,None]*model['feed'][k]
    if settings.shape[1]==5:
        u=barrier_action(model,k,dx,u,settings,loads)
    return np.clip(u*settings[:,0,None],-settings[:,2,None],settings[:,2,None])


def identify(brake,out):
    length=220//brake.response_period
    X=np.array(brake.response_x[:length+1])
    U=np.array(brake.response_u[:length])
    clean=brake.excitation==0
    if not clean.any():raise ValueError('Identification needs unexcited references')
    target=np.median(X[:,clean],axis=1)
    # Relative scales make one unit of tracking error a physically appreciable
    # perturbation. A foot centre contributes two horizontal components.
    scale=np.r_[.02,.02,.02,.06,.06,.035,.15,.15,.18,.65,.65,.65,
                np.full(12,.12),np.full(12,2.),np.full(8,.004),np.full(4,35.)]
    X=(X-target[:,None])/scale
    A=[];B=[];bias=[]
    for t,u in enumerate(U):
        M=np.column_stack((X[t],u,np.ones(len(u))))
        reg=np.r_[np.full(48,3.),np.full(12,.8),.3]
        v=np.linalg.solve(M.T@M+np.diag(reg),M.T@X[t+1])
        A.append(v[:48].T);B.append(v[48:60].T);bias.append(v[-1])
    # Finite-horizon tracking of a stable stop. All forces are physical motor
    # torques; the contact solver, friction, action limits and floor stay fixed.
    gains=[];feeds=[]
    for foot_weight,control_weight,margin in [(2.5,2.5,.0065),(5.,1.5,.006),(12.,1.,.005),(20.,2.,.004),
            (5.,.4,.005),(2.,5.,.005),(10.,1.,.002),(25.,.6,.006)]:
        qcost=np.r_[1.,2.,1.,1.,1.,2.,1.,1.,1.,.3,.3,.4,np.full(12,.15),
                    np.full(12,.07),np.full(8,foot_weight),np.full(4,.04)]
        Q=np.diag(qcost)
        P=Q.copy();g=np.zeros(48)
        K=[];feed=[]
        for t in range(len(U)-1,-1,-1):
            a,b=A[t],B[t]
            solve=np.linalg.solve(np.eye(12)*control_weight+b.T@P@b,b.T)
            gain=-solve@P@a
            f=-solve@(P@bias[t]+g)
            K.append(gain);feed.append(f)
            # Centre excursions have an absolute budget; use some of the margin
            # below 1 cm when the empirical nominal is already close to it.
            desired=np.zeros(48)
            disp=target[t,36:44].reshape(4,2)
            shrink=np.minimum(1,margin/np.maximum(np.linalg.norm(disp,axis=1),1e-6))
            desired[36:44]=((shrink[:,None]-1)*disp).ravel()/scale[36:44]
            g=(a+b@gain).T@(P@bias[t]+g)-Q@desired
            P=Q+a.T@P@(a+b@gain)
            P=(P+P.T)/2
        gains.append(K[::-1]);feeds.append(feed[::-1])
    prediction=[];response=[];offset=[]
    for t in range(len(U)):
        a=np.eye(48);b=np.zeros((48,12));v=np.zeros(48)
        targets=[];actions=[];constants=[]
        for ahead in range(3):
            j=min(t+ahead,len(U)-1)
            a=A[j]@a;b=A[j]@b+B[j];v=A[j]@v+bias[j]
            targets.append(a[36:44])
            actions.append(b[36:44])
            constants.append(v[36:44]+target[j+1,36:44]/scale[36:44])
        prediction.append(targets);response.append(actions);offset.append(constants)
    np.savez_compressed(out,ticks=brake.response_period,scale=scale,target=target[:-1],K=gains[0],feed=feeds[0],gains=gains,feeds=feeds,
                        prediction=prediction,response=response,offset=offset)


def barrier_action(model,k,dx,nominal,settings,loads):
    # Project the uncorrected action using future centre movement, measured in
    # units of 4 mm. Only outward movement near the configured budget is active.
    J=model['response'][k].reshape(3,4,2,12)
    pred=(np.einsum('hij,nj->nhi',model['prediction'][k],dx)+model['offset'][k]).reshape(-1,3,4,2)
    pred+=np.einsum('hlij,nj->nhli',J,nominal)
    norm=np.linalg.norm(pred,axis=3)
    unit=pred/np.maximum(norm[:,:,:,None],1e-5)
    grad=np.einsum('nhli,hlij->nhlj',unit,J).reshape(-1,12,12)
    excess=np.maximum(norm-settings[:,3,None,None]/4,0)
    active=(excess>0)*np.where(loads[:,None,:]>1,1.,.35)*np.array([1.,.7,.5])[None,:,None]
    weighted=grad*active.reshape(-1,12,1)
    normal=weighted.transpose(0,2,1)@grad+settings[:,4,None,None]*np.eye(12)
    correction=np.linalg.solve(normal,weighted.transpose(0,2,1)@excess.reshape(-1,12,1))
    return nominal-correction[:,:,0]
