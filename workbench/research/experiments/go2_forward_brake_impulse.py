"""Minimise measured stance-foot excursions by adjusting a smooth braking torque profile."""
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csr_matrix, hstack, eye, vstack

KNOTS=np.array([0,.10,.18,.27,.36,.46,.56,.75,1.05])
def action(t,curve):
    j=np.clip(np.searchsorted(KNOTS,t)-1,0,len(KNOTS)-2)
    u=np.clip((t-KNOTS[j])/(KNOTS[j+1]-KNOTS[j]),0,1)
    return (1-u)*curve[:,j]+u*curve[:,j+1]


def fit(out,parent,cfgs,rounds):
    from go2_forward_brake_fit import replay
    rng=np.random.default_rng(746)
    n=len(cfgs);c=len(parent.h)//n
    base=np.r_[cfgs[0]['two_catch'],cfgs[0]['catch_shape'],cfgs[0]['joint_tracking']]
    center=np.zeros((len(KNOTS),12))
    if 'brake_curve' in cfgs[0]:
        center[:]=cfgs[0]['brake_curve']
    proposals=[]
    for it in range(rounds):
        spread=[.09,.045,.14,.07,.20][it%5]
        curves=center+rng.normal(size=(n,len(KNOTS),12))*spread
        # Candidate profiles are frozen for an entire physical replay.
        curves[0]=center
        for j,k in enumerate(proposals,1):curves[j]=np.clip(k,-4.,4.)
        parent.trial_curves=np.repeat(curves,c,axis=0)
        m,d=replay(parent,np.tile(base,(n,1)),profiles=True)
        blocks=np.linalg.norm(d,axis=-1).reshape(n,c,22,10,4).max(3)*100
        peak=m[:,:,2]*100
        cost=peak+50*np.maximum(np.abs(m[:,:,3])-.047,0)+2*(1-m[:,:,1])+.04*np.minimum(m[:,:,8],30)
        objective=cost.max(1)+.45*np.quantile(cost,.9,axis=1)+.25*np.maximum(cost-.85,0).mean(1)
        i=np.argmin(objective)
        center=curves[i].copy()
        np.savez_compressed(out/'curve.npz',curve=center)
        print('Impulse',it,'max cm',peak[i].max(),'pass',((peak[i]<=1)&(m[i,:,1]>0)).sum(),'of',c,'held',m[i,:,4].sum(),flush=True)
        # Local measurements constrain each time interval. Torque changes after
        # an observed foot excursion have zero causal influence on that interval.
        delta=(curves-center).reshape(n,-1)
        coefficients=[];values=[]
        for block in range(22):
            y=blocks[:,:,block,:].reshape(n,-1)
            pick=y[i]>.74
            if not pick.any():continue
            time=(block+.5)*.1
            mask=np.repeat((KNOTS<time+.15)&(KNOTS>min(time,1.1)-.40),12)
            x=delta[:,mask]
            G=np.linalg.solve(x.T@x+np.eye(x.shape[1])*spread**2*2.,x.T)@(y[:,pick]-y[i,pick])
            J=np.zeros((pick.sum(),delta.shape[1]));J[:,mask]=G.T
            coefficients.append(J);values.extend(y[i,pick])
        J=np.vstack(coefficients);values=np.array(values)
        # Near-boundary cases stay in the objective; a single worst outlier
        # cannot trade away the rest of the physical starts.
        order=np.argsort(values)[-min(180,len(values)):]
        J=J[order];values=values[order]
        cols=J.shape[1];rows=len(values)
        I=eye(rows);Z=csr_matrix((rows,rows))
        A=vstack((hstack((csr_matrix(J),-np.ones((rows,1)),Z)),hstack((csr_matrix(J),np.zeros((rows,1)),-I))))
        proposals=[]
        for radius,threshold in [(spread,.88),(2*spread,.84)]:
            lp=linprog(np.r_[np.zeros(cols),1.,np.full(rows,.7/rows)],A_ub=A.tocsr(),
                       b_ub=np.r_[-values,threshold-values],bounds=[(-radius,radius)]*cols+[(0,None)]*(rows+1),method='highs')
            if lp.success:
                step=lp.x[:cols].reshape(center.shape)
                proposals.extend(center+s*step for s in (.15,.4,.8,1.25))
        # Averaging close feasible perturbations supplies a second direction
        # when contact switches make one side of the local model unreliable.
        elite=curves[np.argsort(objective)[:4]].mean(0)-center
        proposals.extend(center+s*elite for s in (.5,1.2))


def front_correction(brake,t,feet,vel,axis,side,loads,q):
    """Shape the two front contacts during capture and final settling."""
    from go2_flat_ab import LEG_ORDER,JOINT_ORDER
    if t<.31:
        return np.zeros_like(q)
    settings=brake.front_settings
    time=np.where(brake.events[:,1]>=0,t-brake.events[:,1],t-.46)
    # The first front foot can become light while the other pair takes load;
    # act before reacquiring contact, while its lateral velocity is controllable.
    early=np.exp(-.5*((time-.045)/.055)**2)
    middle=np.exp(-.5*((time-.10)/.075)**2)
    late=np.clip((t-.70)/.18,0,1)
    first=brake.first[:,:2]
    v=vel[:,:2,:2]
    dx=feet[:,:2,:2]-brake.anchors[:,:2,:2]
    ahead=(dx*axis[:,None]).sum(2)
    across=(dx*side[:,None]).sum(2)
    vx=(v*axis[:,None]).sum(2)
    vy=(v*side[:,None]).sum(2)
    side_sign=np.array([1.,-1.])
    # Each coefficient is in torque units; the state terms are normalised
    # by actual contact movements, so one law can handle both start sources.
    hip=(settings[:,0,None]*side_sign-settings[:,1,None]*np.clip(vy/.12,-2,2)
         -settings[:,2,None]*np.clip(across/.008,-2,2))*early[:,None]*first
    sagittal=(settings[:,3,None]-settings[:,4,None]*np.clip(vx/.12,-2,2)
             -settings[:,5,None]*np.clip(ahead/.008,-2,2))*middle[:,None]*~first
    settle=(settings[:,6,None]-settings[:,7,None]*np.clip(ahead/.008,-2,2))*late*first
    out=np.zeros((len(feet),4,3))
    out[:,:2,0]=hip
    out[:,:2,1]=sagittal+settle
    out[:,:2,2]=settings[:,8,None]*middle[:,None]*~first+settings[:,9,None]*late*first
    return np.clip(out.reshape(-1,12)[:,JOINT_ORDER],-6.,6.)


def fit_front(out,parent,cfgs,rounds):
    from go2_forward_brake_fit import replay
    rng=np.random.default_rng(408)
    n=len(cfgs);c=len(parent.h)//n
    base=np.r_[cfgs[0]['two_catch'],cfgs[0]['catch_shape'],cfgs[0]['joint_tracking']]
    elite=np.zeros((1,10));proposals=[]
    for it in range(rounds):
        spread=[.25,.13,.08,.4,.15][it%5]
        designs=elite[rng.integers(len(elite),size=n)]+rng.normal(size=(n,10))*spread
        seeds=list(elite)+proposals
        designs[:len(seeds)]=seeds
        designs=np.clip(designs,-4.,4.)
        parent.trial_front=np.repeat(designs,c,axis=0)
        m,d=replay(parent,np.tile(base,(n,1)),profiles=True)
        s=100*m[:,:,2]
        cost=s+40*np.maximum(abs(m[:,:,3])-.047,0)+2*(1-m[:,:,1])+.04*np.minimum(m[:,:,8],35)
        loss=cost.max(1)+.5*np.quantile(cost,.9,axis=1)+.4*np.mean(np.maximum(cost-.84,0),axis=1)
        order=np.argsort(loss);i=order[0]
        elite=designs[order[:4]].copy()
        np.savez_compressed(out/'front.npz',settings=elite[0])
        print('Front',it,'max cm',s[i].max(),'pass',((s[i]<=1)&(m[i,:,1]>0)).sum(),'of',c,'held',m[i,:,4].sum(),flush=True)
        # Peak per foot and tenth-second window, including the full hold.
        y=np.linalg.norm(d,axis=-1).reshape(n,c,22,10,4).max(3)*100
        mask=y[i]>.76
        values=y[:,mask]
        x=designs-designs[i]
        J=(np.linalg.solve(x.T@x+np.eye(10)*spread**2,x.T)@(values-values[i])).T
        proposals=[]
        for margin in (.78,.88):
            excess=np.maximum(values[i]-margin,0)
            w=.02+excess**2*8
            a=J*w[:,None]
            step=np.linalg.solve(a.T@a+np.eye(10)*.25,a.T@(-excess*w))
            step*=min(1.,2*spread/max(abs(step).max(),1.e-9))
            proposals.extend(elite[0]+rate*step for rate in (.25,.7,1.3))


def fit_bank(out,parent,cfgs,rounds):
    """One common profile, with every proposed update scored on the full bank."""
    from go2_forward_brake_fit import replay
    rng=np.random.default_rng(54977)
    n=len(cfgs);c=len(parent.h)//n
    base=np.r_[cfgs[0]['two_catch'],cfgs[0]['catch_shape'],cfgs[0]['joint_tracking']]
    center=np.array(cfgs[0].get('brake_curve',np.zeros((len(KNOTS),12))))
    proposals=[]
    for it in range(rounds):
        spread=[.08,.04,.12,.035,.16,.06][it%6]
        curves=center+rng.normal(size=(n,c,len(KNOTS),12))*spread
        common=[center,*proposals]
        for j,k in enumerate(common):curves[j]=k
        parent.trial_curves=curves.reshape(-1,len(KNOTS),12)
        m,d=replay(parent,np.tile(base,(n,1)),profiles=True)
        block=np.linalg.norm(d,axis=-1).reshape(n,c,22,10,4).max(3)*100
        peak=100*m[:,:,2]
        cost=peak+3*(1-m[:,:,1])+.025*np.minimum(m[:,:,8],40)+40*np.maximum(np.abs(m[:,:,3])-.048,0)
        if m.shape[2]>9:
            cost+=16*np.maximum(.153-m[:,:,9],0)+1.5*np.maximum(m[:,:,10]-.11,0)+.15*np.maximum(4.7-m[:,:,12],0)
        loss=cost.max(1)+.65*np.quantile(cost,.98,axis=1)+.45*np.mean(np.maximum(cost-.85,0),axis=1)
        i=int(np.argmin(loss[:len(common)]))
        center=curves[i,0].copy()
        np.savez_compressed(out/'curve.npz',curve=center)
        passed=(peak[i]<=1)&(m[i,:,1]>0)
        print('Full bank',it,'max cm',round(peak[i].max(),4),'pass',passed.sum(),'of',c,'hold',m[i,:,4].sum(),flush=True)
        delta=(curves-center).reshape(n,c,-1)
        diff=block-block[i]
        rows=[];values=[]
        for t,leg in zip(*np.where(block[i].max(0)>.72)):
            time=(t+.5)*.10
            mask=np.repeat((KNOTS<time+.15)&(KNOTS>min(1.1,time)-.4),12)
            case_values=block[i,:,t,leg]
            for case in np.flatnonzero(case_values>.79):
                # Pool only nearby measured responses of the same limb and
                # interval. Independent perturbations identify more directions
                # than a separate curve fit with a handful of samples per start.
                near=np.argsort(np.abs(case_values-case_values[case]))[:min(24,c)]
                x=delta[:,near,:][:,:,mask].reshape(-1,mask.sum())
                y=diff[:,near,t,leg].ravel()
                w=np.minimum(1.,.23/np.maximum(abs(y),1e-5))
                g=np.linalg.solve(x.T@(w[:,None]*x)+np.eye(mask.sum())*spread**2*5,x.T@(w*y))
                row=np.zeros(delta.shape[2]);row[mask]=g
                rows.append(row);values.append(case_values[case])
        J=np.array(rows);v=np.array(values)
        order=np.argsort(v)[-min(240,len(v)):]
        J=J[order];v=v[order];r=len(v);cols=len(J[0])
        mat=vstack((hstack((csr_matrix(J),-np.ones((r,1)),csr_matrix((r,r)))),
                    hstack((csr_matrix(J),np.zeros((r,1)),-eye(r))))).tocsr()
        proposals=[]
        for radius,margin in [(spread,.85),(2.5*spread,.88)]:
            lp=linprog(np.r_[np.zeros(cols),1.,np.full(r,1./r)],A_ub=mat,b_ub=np.r_[-v,margin-v],
                bounds=[(-radius,radius)]*cols+[(0,None)]*(r+1),method='highs')
            if lp.success:
                step=lp.x[:cols].reshape(center.shape)
                proposals.extend(np.clip(center+a*step,-4,4) for a in (.18,.5,1.1))
        local=np.argmin(cost,axis=0)
        w=np.maximum(cost[i]-.85,0)**3+.0001
        move=np.average(curves[local,np.arange(c)]-center,axis=0,weights=w)
        proposals.extend(center+a*move for a in (.8,1.8))


def slip_servo(brake,t,feet,vel,axis,side,loads,q):
    """Brake outward stance-foot velocity before it exhausts the travel budget."""
    from go2_flat_ab import LEG_ORDER,JOINT_ORDER
    contact=loads>1.
    if t==0:
        brake.servo_origin=feet.copy()
        brake.servo_contact=contact.copy()
    change=~contact|~brake.servo_contact
    brake.servo_origin[change]=feet[change]
    brake.servo_contact=contact.copy()
    if t<.25:return np.zeros_like(q)
    p=brake.slip_settings
    dx=feet[:,:,:2]-brake.servo_origin[:,:,:2]+p[:,0,None,None]*np.clip(vel[:,:,:2],-.6,.6)
    norm=np.linalg.norm(dx,axis=2)
    risk=np.maximum(0,1-p[:,1,None]/np.maximum(norm,1e-7))
    error=dx*risk[:,:,None]*contact[:,:,None]
    ux=(error*axis[:,None]).sum(2)
    uy=(error*side[:,None]).sum(2)
    first=brake.first
    fx=-np.where(first,p[:,2,None],p[:,3,None])*ux
    fy=-np.where(first,p[:,4,None],p[:,5,None])*uy
    hip,thigh,calf=np.moveaxis(q[:,LEG_ORDER].reshape(-1,4,3),-1,0)
    depth=.213*(np.cos(thigh)+np.cos(thigh+calf))
    xc=-.213*(np.sin(thigh)+np.sin(thigh+calf))
    left=np.array([1.,-1.,1.,-1.])
    torque=np.stack(((depth*np.cos(hip)-.0955*left*np.sin(hip))*fy,
        -depth*fx+xc*np.sin(hip)*fy-p[:,6,None]*ux,
        -.213*np.cos(thigh+calf)*fx-.213*np.sin(thigh+calf)*np.sin(hip)*fy-p[:,6,None]*ux),axis=-1)
    return np.clip(torque.reshape(-1,12)[:,JOINT_ORDER],-p[:,7,None],p[:,7,None])
