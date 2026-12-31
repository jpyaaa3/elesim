"""Fit a single brake law in batched counterfactual rollouts from real gait checkpoints."""
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from go2_forward_two_catch import ForwardTwoCatch
from go2_cts_batch import foot_sample

SCALE=np.array([.023,.04,.04,.035,.017,400,8,.012,.025,12,.23,.45,1100,.22,.025,.25,55,40,1.,
                .03,.04,.008,.008,.02,.025,12,1.2,.18,.18,.13,.035,.025,8])
LO=np.array([.09,.12,-.25,-.09,.025,350,4,.30,-.02,4,.12,.13,0,0,.40,0,50,50,2,
             -.1,-.1,-.03,-.03,-.065,-.065,-8,-2,-.65,-.65,-.55,-.10,-.075,-28])
HI=np.array([.31,.40,.06,.18,.12,3500,80,.38,.16,110,2.5,4,12000,1,.54,1.8,500,450,12,
             .1,.1,.03,.03,.065,.065,70,6,.65,.65,.55,.10,.075,28])


def replay(parent,designs,profiles=False):
    p=parent.plant
    trial=parent.stop.trial
    p.scene.reset(parent.checkpoint)
    p.robot.control_dofs_position(p.targets,dofs_idx_local=p.arms)
    body,old,feet,load,nominal=parent.initial_samples
    samples=SimpleNamespace(body=[body],positions=[old,feet],loads=[load])
    stop=SimpleNamespace(samples=samples,trial=trial,onsets=parent.stop.onsets.copy(),
                         handoff=np.full(len(body),-1),lo=parent.stop.lo,hi=parent.stop.hi)
    conditions=len(body)//len(designs)
    pars=designs.reshape(len(body),-1) if designs.ndim==3 else np.repeat(designs,conditions,axis=0)
    brake=ForwardTwoCatch(stop,pars[:,:19])
    if getattr(parent,'joint_reference',None) is not None:
        brake.joint_reference=parent.joint_reference
        brake.joint_tracking=pars[:,-6:]
        brake.shape=pars[:,19:-6]
    else:
        brake.shape=pars[:,19:]
    if getattr(parent,'response_model',None) is not None:
        brake.response_model=parent.response_model
        brake.response_settings=parent.response_settings
    if getattr(parent,'parent_response',None) is not None:
        brake.parent_response=parent.parent_response
        brake.parent_settings=parent.parent_settings
    if getattr(parent,'brake_curve',None) is not None:brake.brake_curve=parent.brake_curve
    if getattr(parent,'study_transfer',None) is not None:brake.transfer_action=parent.study_transfer
    if getattr(parent,'trial_slip',None) is not None:brake.slip_settings=parent.trial_slip
    if getattr(parent,'trial_front',None) is not None:brake.front_settings=parent.trial_front
    if getattr(parent,'trial_curves',None) is not None:brake.brake_curve=parent.trial_curves
    reach_study=getattr(parent,'trial_short',getattr(parent,'short_front',None))
    if reach_study is not None:
        brake.short_front=reach_study
        brake.slip_settings=getattr(parent,'trial_slip',parent.slip_settings)
        braking_impulse=np.zeros(len(body))
        minimum_knee=np.full(len(body),np.inf)
        reach_peak=np.full(len(body),-np.inf)
    poslog=[body];loads=[load];feet_log=[feet]
    for step in range(220):
        q,dq=p.joints()
        demand=brake.effort(stop.onsets[0]+step//2,step%2,q,dq,nominal)
        torque=np.clip(demand,np.clip(23.5*(-1-dq/30),-23.5,0),np.clip(23.5*(1-dq/30),0,23.5))
        p.robot.control_dofs_force(torque,dofs_idx_local=p.legs)
        p.scene.step()
        xyz,f=foot_sample(p.robot,trial.probe.floor,p.feet)
        b=np.column_stack([p.robot.get_pos().cpu().numpy(),p.robot.get_quat().cpu().numpy(),p.robot.get_vel().cpu().numpy()])
        if reach_study is not None:
            from scipy.spatial.transform import Rotation
            _,_,sole,ground=trial.probe.geometry(knee_metrics=True)
            minimum_knee=np.minimum(minimum_knee,np.minimum(sole,ground).min(1))
            front=np.argmax(~brake.first[:,:2],axis=1)
            pivot=np.column_stack((np.full(len(front),.1934),.0465*(1-2*front),np.zeros(len(front))))
            shoulder=Rotation.from_quat(b[:,[4,5,6,3]]).apply(pivot)+b[:,:3]
            direction=np.column_stack((np.cos(trial.h),np.sin(trial.h)))
            reach=((xyz[np.arange(len(b)),front,:2]-shoulder[:,:2])*direction).sum(1)
            reach_peak=np.maximum(reach_peak,reach)
            if .09<=step*.01<=.8:
                raw=p.robot.get_contacts(with_entity=trial.probe.floor,is_padded=True)
                shear=raw['force_a'][...,:2]*raw['valid_mask'][...,None]
                for j,foot in enumerate(p.feet):
                    sign=(raw['link_a']==foot.idx).float()-(raw['link_b']==foot.idx).float()
                    force=(shear*sign[...,None]).sum(1).cpu().numpy()
                    braking_impulse-=.01*(force*direction).sum(1)*brake.first[:,j]*(brake.stage==1)
        samples.positions=[samples.positions[-1],xyz]
        samples.body=[b];samples.loads=[f]
        feet_log.append(xyz);poslog.append(b);loads.append(f)
    if getattr(parent,'study_transfer',None) is not None:parent.study_obs=brake.transfer_observation
    b=np.array(poslog);load=np.array(loads);xyz=np.array(feet_log)
    moving=load>1
    anchor=xyz[0,:,:,:2].copy()
    slip=np.zeros(len(body))
    residuals=[]
    for t in range(1,221):
        reset=~moving[t-1]|~moving[t]
        anchor[reset]=xyz[t,:,:,:2][reset]
        if profiles:
            residuals.append((xyz[t,:,:,:2]-anchor)*moving[t,:,:,None])
        slip=np.maximum(slip,np.max(np.linalg.norm(xyz[t,:,:,:2]-anchor,axis=2)*moving[t],axis=1))
    axis=np.column_stack([np.cos(trial.h),np.sin(trial.h)])
    distance=np.sum((b[:,:,:2]-b[0,:,:2])*axis,axis=2)
    error=distance[-1]-.48*brake.speed
    speed=np.linalg.norm(b[:,:,7:9],axis=2)
    good=moving.all(2)&(speed<=.03)
    prefix=np.vstack([np.zeros(len(body)),np.cumsum(~good,axis=0)])
    bad=prefix[101:]-prefix[:-101]
    bad=np.where(np.arange(121)[:,None]>=2*stop.handoff,bad,101)
    bad[:,stop.handoff<0]=101
    best_bad=bad.min(0)
    # Full interval from the measured handoff, matching the independent scorer.
    held=np.zeros(len(body),bool);stop_error=np.ones(len(body))
    for t in range(121):
        eligible=(bad[t]==0)&~held
        if eligible.any():
            locked=np.linalg.norm(b[t:t+101,eligible,:2]-b[t,eligible,:2],axis=2).max(0)<=.01
            ii=np.flatnonzero(eligible)[locked];held[ii]=True
            stop_error[ii]=distance[t,ii]-.48*brake.speed[ii]
    w,x,y,z=np.moveaxis(b[:,:,3:7],-1,0)
    angle=np.rad2deg(np.unwrap(np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z)),axis=0)-trial.h)
    net=np.abs(angle[84]-angle[36])
    lateral=np.abs(np.sum((b[:,:,:2]-b[0,:,:2])*axis[:,::-1]*[-1,1],axis=2)).max(0)
    complete=brake.events[:,1]>=0
    physical=(np.abs(error)<=.05)&(np.abs(stop_error)<=.05)&held&complete
    loss=(110*np.maximum(slip-.008,0)+15*slip+140*np.maximum(abs(error)-.042,0)
          +80*np.maximum(np.where(held,abs(stop_error),abs(error))-.045,0)
          +.09*np.minimum(best_bad,35)+.35*~held+1.3*~complete+.06*net
          +8*np.maximum(lateral-.075,0)+30*np.maximum(.29-b[:,:,2].min(0),0))
    result=np.column_stack([loss,physical,slip,error,held,net,brake.events,best_bad])
    if reach_study is not None:
        result=np.column_stack((result,minimum_knee,reach,reach_peak,braking_impulse))
    result=result.reshape(len(designs),conditions,-1)
    if profiles:
        return result,np.stack(residuals,axis=1).reshape(len(designs),conditions,-1,4,2)
    return result


def fit(out,parent,cfgs,rounds):
    rng=np.random.default_rng(1482)
    n=len(cfgs)
    seed=np.r_[cfgs[0]['two_catch'],cfgs[0].get('catch_shape',np.zeros(14))]
    pool=np.array([seed])
    for gen in range(rounds):
        designs=pool[rng.integers(len(pool),size=n)].copy()
        noise=rng.normal(size=designs.shape)*SCALE
        noise*=rng.choice([.12,.28,.55,1.],n,p=[.2,.35,.35,.1])[:,None]
        if gen%3==0:
            noise[:,:19]*=.20
        if gen%3==1:
            noise[:,19:]*=.35
        designs=np.clip(designs+noise,LO,HI)
        designs[:len(pool)]=pool
        result=replay(parent,designs)
        fitness=result[:,:,0].max(1)+.55*result[:,:,0].mean(1)
        order=np.argsort(fitness)
        pool=designs[order[:6]].copy()
        pool[-1]=np.mean(pool[:4],axis=0)
        best=order[0]
        np.savez_compressed(out/f'fit-{gen:02}.npz',parameters=designs,metrics=result,loss=fitness)
        cfg=dict(cfgs[0],two_catch=designs[best,:19].tolist(),catch_shape=designs[best,19:].tolist())
        (out/'best.json').write_text(json.dumps(cfg,indent=2))
        print('brake fit',gen,'max slip cm',round(100*result[best,:,2].max(),3),
              'distance err cm',np.round(100*result[best,:,3],1),'held',result[best,:,4].sum(),'loss',fitness[best],flush=True)


def refine(out,parent,cfgs,rounds,force_profile=False,slip_feedback=False,normal_profile=False):
    """Fit a local response model of individual stance-foot excursions."""
    from scipy.optimize import lsq_linear
    rng=np.random.default_rng(2207)
    n=len(cfgs)
    best=np.r_[cfgs[0]['two_catch'],cfgs[0]['catch_shape']]
    if len(best)==33:
        best=np.r_[best,np.zeros(18)]
    scale=np.r_[SCALE,np.tile([.13,.13,.16,12.,.022,.008],3)]
    lower=np.r_[LO,np.tile([-.7,-.7,-.7,-65.,-.09,-.045],3)]
    upper=np.r_[HI,np.tile([.7,.7,.7,65.,.09,.045],3)]
    if force_profile:
        if len(best)==51:
            best=np.r_[best,np.zeros(72)]
        scale=np.r_[scale,np.full(72,16.)]
        lower=np.r_[lower,np.full(72,-45.)]
        upper=np.r_[upper,np.full(72,45.)]
    if slip_feedback:
        if len(best)==123:best=np.r_[best,np.zeros(24)]
        scale=np.r_[scale,np.tile([1700.,1700.,420.,420.],6)]
        limits=np.tile([6800.,6800.,1680.,1680.],6)
        lower=np.r_[lower,-limits];upper=np.r_[upper,limits]
    if normal_profile:
        if len(best)==147:best=np.r_[best,np.zeros(48)]
        scale=np.r_[scale,np.full(48,28.)]
        lower=np.r_[lower,np.full(48,-75.)]
        upper=np.r_[upper,np.full(48,75.)]
    joint_track=getattr(parent,'joint_reference',None) is not None
    if joint_track:
        best=np.r_[best,cfgs[0]['joint_tracking']]
        scale=np.r_[scale,[100.,100.,80.,2.,2.,1.6]]
        lower=np.r_[lower,[-15.,-15.,-15.,-.15,-.15,-.15]]
        upper=np.r_[upper,[210.,210.,160.,5.,5.,5.]]
    spread=.12
    proposals=[]
    for gen in range(rounds):
        steps=rng.normal(size=(n,len(best)))*spread
        if force_profile:
            steps[:,:51]*=.12
        if slip_feedback:
            steps[:,:123]*=.30
        if normal_profile:
            steps[:,:147]*=.25
        if joint_track:
            steps[:,:-6]*=.25
        steps*=rng.choice([.35,.65,1.2],size=(n,1))
        designs=np.clip(best+steps*scale,lower,upper)
        designs[0]=best
        for i,candidate in enumerate(proposals,1):
            designs[i]=np.clip(candidate,lower,upper)
        m,d=replay(parent,designs,profiles=True)
        excursion=np.linalg.norm(d,axis=-1)*100
        peak=100*m[:,:,2].max(axis=1)
        bad=m[:,:,8].max(1)
        err=np.abs(m[:,:,3]).max(1)
        loss=peak+.3*np.maximum(excursion-.72,0).reshape(n,-1).mean(1)+45*np.maximum(err-.045,0)+.15*bad+2*(1-m[:,:,1].min(1))
        loss+=.06*np.quantile(excursion.reshape(n,-1),.98,axis=1)
        i=np.argmin(loss)
        best=designs[i].copy()
        cfg=dict(cfgs[0],two_catch=best[:19].tolist(),catch_shape=best[19:-6 if joint_track else None].tolist())
        if joint_track:cfg['joint_tracking']=best[-6:].tolist()
        (out/'best.json').write_text(json.dumps(cfg,indent=2))
        print('Refine',gen,'slip cm',peak[i],'dist cm',err[i]*100,'held',m[i,:,4].sum(),flush=True)
        np.savez_compressed(out/f'refine-{gen:02}.npz',metrics=m,parameters=designs,loss=loss)
        delta=(designs-best)/scale
        close=(bad<8)&(peak<peak[i]+1.2)
        if close.sum()<36:close=np.argsort(loss)[:min(60,n)]
        x=delta[close]
        inverse=np.linalg.solve(x.T@x+np.eye(len(best))*.006,x.T)
        # Include the actual peak of each interval and avoid weighting a
        # stationary late-hold error repeatedly at every physics sample.
        maxima=excursion[i].reshape(m.shape[1],22,10,4).argmax(axis=2)
        groups=np.arange(22)[None,:,None]*10+maxima
        active=np.zeros_like(excursion[i],dtype=bool)
        np.put_along_axis(active,groups,True,axis=1)
        active &= excursion[i]>.62
        raw=d[:,active,:]*100
        direction=raw[i]/np.maximum(np.linalg.norm(raw[i],axis=-1,keepdims=True),1e-5)
        signed=(raw*direction).sum(-1)
        values=np.column_stack([signed,100*m[:,:,3]])
        J=(inverse@(values[close]-values[i])).T
        proposals=[]
        for threshold in (.72,.84,.95):
            excess=np.maximum(signed[i]-threshold,0)
            w=np.r_[np.maximum(.05,excess*3)**2,np.full(m.shape[1],.14)]
            target=np.r_[-excess,-np.sign(m[i,:,3])*np.maximum(np.abs(100*m[i,:,3])-3.1,0)]
            lhs=np.vstack([J*w[:,None],np.eye(len(best))*.45])
            rhs=np.r_[target*w,np.zeros(len(best))]
            shift=lsq_linear(lhs,rhs,bounds=(-2*spread,2*spread)).x
            proposals.extend(best+step*shift*scale for step in (.4,.8,1.3,2.))
        if gen%5==4:spread=rng.choice([.065,.10,.18,.3])

def fit_slip(out,parent,cfgs,rounds):
    """Select one anticipatory contact servo for the entire calibration bank."""
    n=len(cfgs); conditions=len(parent.h)//n
    base=np.r_[cfgs[0]['two_catch'],cfgs[0]['catch_shape'],cfgs[0]['joint_tracking']]
    rng=np.random.default_rng(451)
    best=np.asarray(cfgs[0]['slip_settings'],dtype=float)
    unit=np.array([.009,.001,350.,350.,400.,400.,45.,.5])
    for it in range(rounds):
        step=rng.normal(size=(n,len(best)))*unit
        step*=rng.choice([.12,.4,1.],n)[:,None]
        designs=np.clip(best+step,[.012,.003,-100.,-100.,0.,0.,-250.,1.],[.095,.009,3200.,3200.,4500.,4500.,250.,7.])
        designs[0]=best
        parent.trial_slip=np.repeat(designs,conditions,axis=0)
        m=replay(parent,np.tile(base,(n,1)))
        cost=1000*m[:,:,2]+30*(1-m[:,:,1])
        loss=cost.max(1)+.35*np.quantile(cost,.97,axis=1)+.10*cost.mean(1)
        i=loss.argmin()
        best=designs[i].copy()
        np.savez_compressed(out/'servo.npz',settings=best)
        print('Servo',it,'max mm',cost[i].max(),'pass',(cost[i]<=10).sum(),'of',conditions,flush=True)
