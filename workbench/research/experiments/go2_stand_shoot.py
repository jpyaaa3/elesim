"""Fit terminal foot placements with physically integrated, matched brake snapshots."""
import argparse
import os

# Dense fits are only 72-144 columns. A separate full-size BLAS pool for
# every rollout can take longer than the physics on a many-core GPU host.
if __name__=='__main__':
    for variable in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
        os.environ[variable]='1'
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from go2_stand_trajectory import BrakeLead,StandTrajectory,STAND_Q,command,neutral
from go2_knee_entry import build_knee_trial
from go2_cts_batch import foot_sample
from go2_stop28 import EVIDENCE,foot_offsets,leg_angles
import go2_flat_ab as ab


def brake_placement_seed(teacher,indices,motors,ref,start,knots,gains,mode):
    """Morph the measured brake into the loaded Stand frame during each swing."""
    lanes=len(indices)
    coeff=np.zeros((lanes,knots,4,3))
    controller=StandTrajectory(coeff.copy(),ref,start*.01,-1,gains,front_handoff=mode)
    target_q=leg_angles(ref['feet'])
    def nominal_foot(goal):
        relative=(goal-STAND_Q)[:,ab.LEG_ORDER].reshape(lanes,4,3)
        return foot_offsets(relative+target_q)
    # Registered final footprint in the measured brake's resting world frame.
    end=teacher['body'][-1,indices]
    heading=teacher['heading'][indices]
    yaw=Rotation.from_euler('z',heading).as_matrix()
    final_delta=end[:,None,:2]+np.einsum('nij,fj->nfi',yaw[:,:2,:2],ref['feet'][:,:2])-teacher['feet'][-1,indices,:,:2]
    trim=[]
    for tick in range(start,start+61):
        t=(tick-start)*.01
        body=teacher['body'][tick,indices]
        foot=teacher['feet'][tick,indices]
        load=teacher['loads'][tick,indices]
        q=teacher['state'][tick,indices][:,motors+1]
        dq=teacher['velocity'][tick,indices][:,motors]
        tau=teacher['effort'][tick,indices]
        goal,_,_=controller.goals(np.full(lanes,tick*.01),q,dq,tau,foot,load,body,heading,teacher['loads'][tick-1,indices])
        rot=Rotation.from_quat(body[:,[4,5,6,3]]).as_matrix()
        actual=np.einsum('nji,nfj->nfi',rot,foot-body[:,None,:3])
        if tick==start:progress=np.zeros_like(load)
        # Move each footprint while its leg is light, then retain the offset.
        progress=np.minimum(1,progress+.12*(load<8.))
        fade=np.clip((t-.20)/.29,0,1)
        fade=fade**2*(3-2*fade)
        position=foot.copy()
        position[:,:,:2]+=np.maximum(progress,fade)[:,:,None]*final_delta
        mid=body[:,:3].copy()
        mid[:,2]+=fade*(ref['body'][2]-end[:,2])
        ideal=np.einsum('nji,nfj->nfi',rot,position-mid[:,None])
        effective=q+(tau+ref['kd']*dq)/ref['kp']
        desired=nominal_foot(effective)+(ideal-actual)
        desired=(1-fade)*desired+fade*ref['feet']
        blend=np.clip(t/.11,0,1)
        weight=blend**2*(3-2*blend)
        trim.append(np.clip((desired-nominal_foot(goal))/max(.24,weight),-.10,.10))
    ticks=np.rint(np.arange(knots)*60/knots).astype(int)
    ticks[0]=2
    return np.asarray(trim)[ticks].swapaxes(0,1)


def first_catch_modes(teacher,records,begin,start):
    """Motor-space directions from the measured first-catch slip of each foot."""
    feet=teacher['feet'][:start+1]
    contact=teacher['loads'][:start+1]>1.
    anchor=feet[0].copy()
    peaks=np.zeros(contact.shape[1:])
    directions=np.zeros((*peaks.shape,3))
    peak_tick=np.full(peaks.shape,begin)
    for tick in range(1,start+1):
        reset=~(contact[tick-1]&contact[tick])
        anchor[reset]=feet[tick,reset]
        if tick<begin:continue
        delta=feet[tick]-anchor
        length=np.linalg.norm(delta[...,:2],axis=2)
        update=contact[tick]&(length>peaks)
        peaks[update]=length[update]
        directions[update]=delta[update]
        peak_tick[update]=tick
    lanes,legs=np.indices(peaks.shape)
    quat=teacher['body'][peak_tick,lanes,3:7]
    rot=Rotation.from_quat(quat[...,[1,2,3,0]].reshape(-1,4))
    directions[:,:,2]=0.
    unit=directions/np.maximum(peaks[:,:,None],1.e-5)
    local=rot.inv().apply(unit.reshape(-1,3)).reshape(unit.shape)
    q=records[lanes,peak_tick-begin,:12][:,:,ab.LEG_ORDER].reshape(*peaks.shape,4,3)[lanes,legs,legs]
    xyz=foot_offsets(q)
    trim=leg_angles(xyz-.003*local)-leg_angles(xyz)
    # The opposite diagonal may take load while the slipping foot unloads.
    # Probe the four feet separately so the fit can preserve net yaw.
    order=peaks.argsort(axis=1)[:,::-1]
    modes=np.zeros((4,len(peaks),3,4,3))
    for rank,foot in enumerate(order.T):
        ids=np.arange(len(peaks))
        phase=(peak_tick[ids,foot]-begin)*2/(start-begin)
        time=np.exp(-.5*((np.arange(3)[None,:]-phase[:,None]+.45)/.82)**2)
        modes[rank,ids,:,foot]=time[:,:,None]*trim[ids,foot,None,:]
    return modes


def support_modes(displacement,peak_tick,heading,start,hold_age,knots):
    """Derive placement and unloading probes from the actual currently loaded foot."""
    lanes=np.arange(len(heading))
    magnitude=np.linalg.norm(displacement,axis=-1)
    order=magnitude.argsort(axis=1)[:,::-1]
    modes=np.zeros((4,len(lanes),knots+2,4,3))
    c,s=np.cos(heading),np.sin(heading)
    for rank in range(2):
        foot=order[:,rank]
        delta=displacement[lanes,foot]/np.maximum(magnitude[lanes,foot,None],1.e-6)
        local=np.column_stack((c*delta[:,0]+s*delta[:,1],-s*delta[:,0]+c*delta[:,1]))
        age=np.clip((peak_tick[lanes,foot]-start)*.01-.055,0.,hold_age+.07)
        centers=np.r_[np.arange(knots)*.60/knots,hold_age-.17,hold_age-.01]
        w=np.exp(-.5*((centers[None]-age[:,None])/.105)**2)
        modes[rank,lanes,:,foot,:2]=.003*w[:,:,None]*local[:,None]
        modes[rank+2,lanes,:,foot,2]=.0025*w
        modes[rank+2,lanes,:,3-foot,2]=-.0015*w
    return modes


def first_catch_yaw(teacher,records,begin,start):
    """Joint torques for a pure yaw moment on the measured early support pair."""
    tick=np.rint(np.linspace(begin,start,3)).astype(int)
    foot=teacher['feet'][tick,...,:2]
    load=np.maximum(teacher['loads'][tick]-1.,0.)
    share=load/np.maximum(load.sum(-1,keepdims=True),1.)
    arm=foot-(foot*share[...,None]).sum(2,keepdims=True)
    denominator=np.maximum(.012,(share*(arm**2).sum(-1)).sum(-1))
    reaction=share[...,None]*np.stack((-arm[...,1],arm[...,0]),axis=-1)/denominator[...,None,None]
    body=teacher['body'][tick]
    r=Rotation.from_quat(body[...,[4,5,6,3]].reshape(-1,4)).as_matrix().reshape(*body.shape[:2],3,3)
    force=-np.einsum('tnji,tnfj->tnfi',r[...,:2,:2],reaction)
    # Use the stance leg's actual translational Jacobian. The actuator trim
    # in BrakeLead is expressed in radians at 60 Nm/rad.
    q=records[:,tick-begin,:12].swapaxes(0,1)[...,ab.LEG_ORDER].reshape(*load.shape,3)
    eps=1.e-5
    torque=np.zeros_like(q)
    for j in range(3):
        step=np.zeros(3);step[j]=eps
        jac=(foot_offsets(q+step)-foot_offsets(q-step))/(2*eps)
        torque[...,j]=(jac[...,:2]*force).sum(-1)
    return torque.swapaxes(0,1)/60.


def run(args):
    if args.smooth_front and not (args.direction==-1 and args.individual and args.acceptance):
        raise ValueError('Front landing refinement requires the backward stop and physical acceptance scoring')
    if args.support_probes and not (args.knots and args.settle and args.linearize and args.lead_begin is not None):
        raise ValueError('Load probes require a first catch, foot placement knots, and a calibrated settling interval')
    if args.acceptance and not (args.individual and args.guided):
        raise ValueError('Physical hold scoring requires individual constrained fits')
    if args.robust_entry and not args.acceptance:
        raise ValueError('Entry robustness requires the physical acceptance criteria')
    if args.donor_derivatives and not (args.demonstrations and args.lead_begin is not None):
        raise ValueError('Donor sensitivities require a calibrated first catch and verified demonstrations')
    with np.load(args.teacher) as ar: teacher=dict(ar)
    if args.more:
        keys=('state','velocity','effort','body','feet','loads','arm','heading','command_phase','origin')
        with np.load(args.more) as extra:
            teacher={k:np.concatenate((teacher[k],extra[k]),axis=0 if k in ('arm','heading','command_phase','origin') else 1)
                     for k in keys}
    fit_indices=None
    if args.fit_indices:
        fit_indices=np.loadtxt(args.fit_indices,dtype=int,ndmin=1)
        if (len(fit_indices)!=len(set(fit_indices)) or fit_indices.min()<0 or
                fit_indices.max()>=teacher['state'].shape[1]):
            raise ValueError('Invalid subset of measured braking entries')
        teacher={k:np.take(teacher[k],fit_indices,axis=0 if k in ('arm','heading','command_phase','origin') else 1)
                 for k in ('state','velocity','effort','body','feet','loads','arm','heading','command_phase','origin')}
    if args.individual and not args.guided: raise ValueError('Individual physical fits require explicit constraint scoring')
    count=teacher['state'].shape[1]
    block_size=4*((count+3)//4)
    replicas=3 if args.robust_entry else 1
    condition_map=np.tile(np.arange(block_size)%count,replicas)
    conditions=len(condition_map)
    with np.load(args.reference) as ar: ref=dict(ar)
    with np.load(EVIDENCE/'curated/planning/go2_home_backward_28_idle.npz') as ar: idle=dict(ar)
    trial=build_knee_trial(idle,[(0,-8),(0,-1),(1,-8),(1,-1)],args.batch*conditions//4)
    plant=trial.plant
    for method,key in [(plant.robot.set_dofs_kp,'kp'),(plant.robot.set_dofs_kv,'kd')]:
        method(ref[key],dofs_idx_local=plant.legs)
    # A consistent 4-lane set per candidate, cycling the smaller training bank.
    lanes=np.tile(condition_map,args.batch)
    headings=teacher['heading'][lanes]
    axis=np.column_stack((np.cos(headings),np.sin(headings)))
    v0=(teacher['body'][0,lanes,7:9]*axis).sum(1)
    request=teacher['body'][0,lanes,:2].copy()
    rng=np.random.default_rng(3079)
    start=args.start
    begin=args.lead_begin if args.lead_begin is not None else start
    lead_records=None
    if begin!=start:
        if not (args.individual and 0<=begin<start):raise ValueError('First catch requires an earlier measured entry')
        motors=np.asarray(plant.legs)
        # The floating base has one additional quaternion coordinate in qpos.
        samples=np.concatenate((teacher['state'][begin:start+1,...,motors+1],
                                teacher['velocity'][begin:start+1,...,motors],
                                teacher['effort'][begin:start+1]),axis=-1)
        lead_records=samples.swapaxes(0,1)
        lead_modes=first_catch_modes(teacher,lead_records,begin,start)
        lead_modes=lead_modes[:,condition_map]
        if args.early_moment:
            lead_moment=first_catch_yaw(teacher,lead_records,begin,start)[condition_map]
    args.out.mkdir(parents=True,exist_ok=True)
    elites=np.array([neutral()]) if args.seed is None else np.load(args.seed)['coeff'][None]
    seed_lanes=None
    if args.seed:
        with np.load(args.seed) as seed:
            if 'signatures' in seed:
                seed_t=int(round(100*float(seed.get('lead_begin',seed['start']))))
                plant.scene.reset(trial.bank)
                plant.robot.set_qpos(teacher['state'][seed_t,lanes])
                plant.robot.set_dofs_velocity(teacher['velocity'][seed_t,lanes])
                q0,dq0=plant.joints()
                feature=np.column_stack((q0,dq0*.08))[:conditions]
                seed_lanes=np.linalg.norm(feature[:,None]-seed['signatures'],axis=2).argmin(1)
    existing_trim=None;existing_settle=None
    if args.seed:
        with np.load(args.seed) as seed:
            if 'lead_records' in seed:
                existing_trim=elites[...,:3,:,:]
                elites=elites[...,3:,:,:]
            if bool(seed.get('settle',False)):
                existing_settle=elites[...,-2:,:,:]
                elites=elites[...,:-2,:,:]
    m=elites.shape[-3]
    if args.knots and m!=args.knots:
        t=np.arange(args.knots)*m/args.knots
        i=t.astype(int);u=(t-i)[:,None,None]
        pad=np.concatenate((elites,np.zeros_like(elites[...,:1,:,:])),axis=-3)
        elites=(1-u)*pad[...,i,:,:]+u*pad[...,i+1,:,:]
    if lead_records is not None:
        trim=existing_trim if existing_trim is not None else np.zeros_like(elites[...,:3,:,:])
        elites=np.concatenate((trim,elites),axis=-3)
    if args.settle:
        if not args.individual:raise ValueError('Settling offsets require a calibrated motor-state profile')
        tail=existing_settle if existing_settle is not None else np.zeros_like(elites[...,:2,:,:])
        elites=np.concatenate((elites,tail),axis=-3)
    best_score=np.inf
    guidance=[]
    gain_guidance=[]
    history=[]
    responses=[]
    support=None
    elite_feedback=np.array([[1.6,.095,.55,.65]])
    if args.seed and 'feedback' in np.load(args.seed):
        elite_feedback=np.load(args.seed)['feedback'][None]
    if args.protect and elite_feedback.shape[-1]==4:
        add=np.broadcast_to([.80,1.,1.4,.01],(*elite_feedback.shape[:-1],4))
        elite_feedback=np.concatenate((elite_feedback,add),axis=-1)
    if args.placement and elite_feedback.shape[-1]==8:
        add=np.broadcast_to([0.,0.,0.,0.],(*elite_feedback.shape[:-1],4))
        elite_feedback=np.concatenate((elite_feedback,add),axis=-1)
    if args.anchored and elite_feedback.shape[-1]==12:
        add=np.broadcast_to([0.,0.,0.,0.],(*elite_feedback.shape[:-1],4))
        elite_feedback=np.concatenate((elite_feedback,add),axis=-1)
    if args.wrench and elite_feedback.shape[-1]==16:
        add=np.broadcast_to([0.,0.,0.,3.],(*elite_feedback.shape[:-1],4))
        elite_feedback=np.concatenate((elite_feedback,add),axis=-1)
    if args.force_knots and elite_feedback.shape[-1]==20:
        elite_feedback=np.concatenate((elite_feedback,np.zeros((*elite_feedback.shape[:-1],10))),axis=-1)
    if args.world_landing and elite_feedback.shape[-1]==30:
        add=np.broadcast_to([0.,.045,0.],(*elite_feedback.shape[:-1],3))
        elite_feedback=np.concatenate((elite_feedback,add),axis=-1)
    if args.heading_trim and elite_feedback.shape[-1]==33:
        elite_feedback=np.pad(elite_feedback,[(0,0)]*(elite_feedback.ndim-1)+[(0,1)])
    if args.individual:
        if elites.ndim==4:elites=np.repeat(elites[:,None],conditions,axis=1)
        else:elites=elites[:,seed_lanes if seed_lanes is not None else np.arange(conditions)%elites.shape[1]]
        if elite_feedback.ndim==2:elite_feedback=np.repeat(elite_feedback[:,None],conditions,axis=1)
        else:elite_feedback=elite_feedback[:,seed_lanes if seed_lanes is not None else np.arange(conditions)%elite_feedback.shape[1]]
    if args.brake_placement_seed:
        seeded=brake_placement_seed(teacher,condition_map,np.asarray(plant.legs),ref,start,args.knots,
                                    elite_feedback[0],args.front_handoff)[None]
        if args.front_handoff>=4 and args.seed:
            ambiguous=(teacher['loads'][start,condition_map,:2]>10.).all(1)
            elites[:,ambiguous]=seeded[:,ambiguous]
        else:
            elites=seeded
    demonstrations=None
    if args.demonstrations:
        if not (args.linearize and lead_records is not None and args.verified_indices):
            raise ValueError('Physical demonstrations require verified entries and a moving first catch')
        keep=np.loadtxt(args.verified_indices,dtype=int,ndmin=1)
        with np.load(args.demonstrations) as bank:
            for key,value in [('direction',args.direction),('start',start*.01),('lead_begin',begin*.01),
                              ('hold_age',args.hold_age),('blend',args.blend),('settle',args.settle)]:
                np.testing.assert_allclose(bank[key],value)
            # Match the measured moving first catch, including its direction
            # of travel. Keep the recipient's nominal motor history intact.
            donor=bank['lead_records'][keep,:,0:24].copy()
            current=lead_records[:,:,0:24].copy()
            donor[:,:,12:]*=.08;current[:,:,12:]*=.08
            metric=((current[:,None,::3]-donor[None,:,::3])**2).sum((2,3))
            neighbors=len(keep) if args.scan_donors else min(12,len(keep))
            nearest=keep[metric.argsort(1)[:,:neighbors]]
            nearest=nearest[condition_map]
            demo_feedback=bank['feedback']
            if demo_feedback.shape[1]==30 and elite_feedback.shape[-1]>=33:
                demo_feedback=np.column_stack((demo_feedback,np.broadcast_to([0.,.045,0.],(len(demo_feedback),3))))
            if demo_feedback.shape[1]==33 and elite_feedback.shape[-1]==34:
                demo_feedback=np.pad(demo_feedback,((0,0),(0,1)))
            demonstrations=(bank['coeff'][nearest],demo_feedback[nearest])
            if demonstrations[0].shape[2:]!=elites.shape[2:] or demonstrations[1].shape[-1]!=elite_feedback.shape[-1]:
                raise ValueError('Incompatible demonstration controller')
    for gen in range(args.rounds):
        scan=demonstrations is not None and args.scan_donors and gen<4
        parent_ids=rng.integers(len(elites),size=args.batch)
        candidates=elites[parent_ids].copy()
        feedback=elite_feedback[parent_ids].copy()
        feedback+=rng.normal(size=feedback.shape)*np.array([.35,.025,.22,.22,.035,.18,.35,.005,.15,.012,.025,.008,.16,.22,.008,.007,45.,3.,18.,.8,*([.8]*5),*([3.]*5),.35,.018,.12,.012])[:feedback.shape[-1]]
        lower=[-1,-.1,-1,-1,.63,.1,0.,-.01,-.4,-.025,-.05,-.044,0,-.5,-.030,-.015,0.,0.,0.,.1,*([-12.]*5),*([-50.]*5),0.,0.,-.25,-.08][:feedback.shape[-1]]
        upper=[5,.35,3,3,1.05,2.5,6.,.05,1.8,.13,.24,.044,1.3,2.,.055,.07,600.,65.,280.,15.,*([12.]*5),*([50.]*5),2.5,.14,.8,.08][:feedback.shape[-1]]
        feedback=np.clip(feedback,lower,upper)
        feedback[:len(elites)]=elite_feedback
        noise=rng.normal(size=candidates.shape)*[.030,.019,.024]
        noise[...,1:,:,:]+=.45*noise[...,:-1,:,:]
        candidates+=noise*rng.choice([.22,.5,1.1],size=(args.batch,)+(1,)*(noise.ndim-1))
        candidates[:len(elites)]=elites
        if args.guided:
            center=elites[0]
            for j,proposal in enumerate(guidance[:6]):
                candidates[len(elites)+j]=proposal
            half=args.batch//2
            sigma=[.003,.006,.0015,.011][gen%4]
            feedback[half:]=elite_feedback[0]
            feedback[len(elites):len(elites)+len(guidance)]=elite_feedback[0]
            if gain_guidance:
                feedback[len(elites):len(elites)+len(gain_guidance)]=gain_guidance
            directions=rng.normal(size=candidates[half::2].shape)
            if args.history:
                # Coherent trunk translations and a rotation of the footprint
                # have a stronger physical signal than independent joint noise.
                modes=rng.normal(size=(*directions.shape[:-2],4))
                modes[...,1:,:]+=.75*modes[...,:-1,:]
                directions*=.65
                directions+=modes[...,:3][...,None,:]*.75
                directions[...,0]-=modes[...,3,None]*ref['feet'][:,1]*3.
                directions[...,1]+=modes[...,3,None]*ref['feet'][:,0]*3.
            candidates[half::2]=center+sigma*directions
            candidates[half+1::2]=center-sigma*directions[:len(candidates[half+1::2])]
        if args.linearize:
            if not args.individual:raise ValueError('Local trajectory linearization requires independent physically measured starts')
            probe_start=13 if demonstrations is not None else 7
            dimensions=(args.batch-probe_start)//2
            if args.full_jacobian:
                total=int(np.prod(candidates.shape[-3:]))+feedback.shape[-1]
                if dimensions<total:raise ValueError(f'The full Jacobian needs at least {probe_start+2*total} candidates')
                dimensions=total
                if args.handoff_transfer and args.batch<probe_start+2*total+7:
                    raise ValueError('Allow at least seven additional candidates for forefoot transfer probes')
            phase_count=candidates.shape[-3]
            step_size=[.0025,.0013,.004,.007][gen%4]
            tangential=np.column_stack((-ref['feet'][:,1],ref['feet'][:,0],np.zeros(4)))
            patterns=[tangential*3,np.tile([1.,0,0],(4,1)),np.tile([0,1.,0],(4,1)),
                      np.tile([0.,0,1.],(4,1))]
            patterns.extend([np.eye(4)[:,leg,None]*np.eye(3)[axis] for leg in range(4) for axis in (0,1,2)])
            patterns.extend([np.column_stack((np.zeros(4),np.zeros(4),v)) for v in
                             ([1.,1.,-1.,-1.],[1.,-1.,1.,-1.],[1.,-1.,-1.,1.])])
            directions=[]
            for k in range(dimensions):
                shape=patterns[(3*gen+k)%len(patterns)]
                if k%4==0:shape=tangential*3
                center_knot=((k*5+gen*3)%phase_count)
                window=np.exp(-.5*((np.arange(phase_count)-center_knot)/(1.1+.5*(gen%3)))**2)
                directions.append(window[:,None,None]*shape*step_size)
            directions=np.stack(directions)
            gain_dirs=np.zeros((dimensions,feedback.shape[-1]))
            if args.force_knots:
                # Identify the yaw and forward impulse on each share of the
                # final double-landing support interval, independently of IK.
                for j in range(min(10,dimensions)):
                    if gen%4!=3 or j%2==0:
                        channel=(j+gen)%10
                        gain_dirs[j,20+channel]=(.16 if channel<5 else .8)*[1.,2.,.5,1.5][gen%4]
                        directions[j]=0.
                if args.response_memory and dimensions>=12:
                    # Include the measured-state stabilizers as well as the
                    # scheduled forces. The archived temporal responses keep
                    # the previously identified placement directions usable.
                    channel=(gen*3)%20
                    gain_step=(.12,.005,.06,.06,.014,.08,.10,.002,.07,.005,
                               .008,.002,.06,.06,.003,.002,18.,1.2,7.,.28)
                    gain_dirs[-2,channel]=gain_step[channel]
                    directions[-2]=0.
            if lead_records is not None:
                # Perturb first-catch motor effort separately from the later
                # foot-placement trajectory and its steering moments.
                for j in range(0,dimensions,3):
                    gain_dirs[j]=0.
                    directions[j]=0.
                    knot=(gen+j//3)%3
                    leg=(gen+j)%4
                    joint=(gen//3+j//3)%3
                    directions[j,knot,leg,joint]=step_size
                lane_dirs=np.broadcast_to(directions[:,None],(dimensions,conditions,*directions.shape[1:])).copy()
                for rank,j in enumerate(range(0,min(dimensions,12),3)):
                    lane_dirs[j]=0.
                    lane_dirs[j,:,:3]=lead_modes[(rank+gen//4)%4]*[1.,.55,1.5,.8][gen%4]
            else:
                lane_dirs=directions[:,None]
            if args.settle:
                for i,k in enumerate(range(2,dimensions,4)):
                    lane_dirs[k]=0.
                    gain_dirs[k]=0.
                    pattern=patterns[(gen+3*i)%len(patterns)] if i else tangential*3
                    lane_dirs[k,:,-1-(gen+i)%2]=step_size*pattern
            if args.support_probes and support is not None:
                for i,k in enumerate(range(1,min(dimensions,16),4)):
                    lane_dirs[k]=0.
                    gain_dirs[k]=0.
                    lane_dirs[k,:,3:]=support[(i+gen)%4]*[1.,.6,1.7,1.1][gen%4]
            if args.world_landing:
                for i,k in enumerate(range(dimensions-3,dimensions)):
                    lane_dirs[k]=0.
                    gain_dirs[k]=0.
                    gain_dirs[k,30+i]=(.36,.018,.08)[i]
            if args.heading_trim:
                # Rotate the swing footprint, or turn and brake the torso
                # with opposite stance moments on successive time intervals.
                for k in (2,5):
                    lane_dirs[k]=0.
                    gain_dirs[k]=0.
                gain_dirs[2,33]=.008*[1.,2.,.5,1.5][gen%4]
                first=gen%4
                gain_dirs[5,20+first]=.85
                gain_dirs[5,21+first]=-.85
            if args.early_moment:
                for k,shape in zip((0,3,6),([1.,1.,.5],[-1.,.4,1.],[0.,1.,-.8])):
                    gain_dirs[k]=0.;lane_dirs[k]=0.
                    lane_dirs[k,:,:3]=lead_moment*np.asarray(shape)[None,:,None,None]*[1.,2.,.5,1.5][gen%4]
            if args.full_jacobian:
                shape=candidates.shape[-3:]
                count_foot=int(np.prod(shape))
                basis=np.zeros((dimensions,*shape))
                scale=np.full(shape,.0018)
                if lead_records is not None:scale[:3]=.006
                amplitude=(1.,.5,1.6,.8)[gen%4]
                basis[:count_foot]=np.eye(count_foot).reshape(count_foot,*shape)*scale*amplitude
                lane_dirs=np.broadcast_to(basis[:,None],(dimensions,conditions,*shape)).copy()
                gain_dirs[:]=0.
                scales=[.14,.008,.08,.08,.02,.11,.15,.002,.08,.008,.012,.003,.08,.08,.004,.003,
                        18.,1.2,8.,.28,*([.4]*5),*([1.8]*5),.25,.014,.06,.005]
                gain_dirs[count_foot:]=amplitude*np.diag(scales[:feedback.shape[-1]])
            lane_gain_dirs=np.broadcast_to(gain_dirs[:,None],(dimensions,conditions,gain_dirs.shape[-1]))
            if args.donor_derivatives:
                demo_coeff,demo_gain=demonstrations
                lane_gain_dirs=lane_gain_dirs.copy()
                for k in range(7,dimensions,3):
                    donor=(gen*3+k)%demo_coeff.shape[1]
                    fraction=(.02,.045,.09)[(gen+k)%3]
                    lane_dirs[k]=fraction*(demo_coeff[:,donor]-elites[0])
                    lane_gain_dirs[k]=fraction*(demo_gain[:,donor]-elite_feedback[0])
            lane_dirs=lane_dirs*args.difference_scale
            lane_gain_dirs=lane_gain_dirs*args.difference_scale
            candidates[:]=elites[0];feedback[:]=elite_feedback[0]
            for k,proposal in enumerate(guidance[:6]):candidates[1+k]=proposal
            for k,proposal in enumerate(gain_guidance[:6]):feedback[1+k]=proposal
            if demonstrations is not None:
                demo_coeff,demo_gain=demonstrations
                for k in range(6):
                    j=(gen+k//2)%demo_coeff.shape[1]
                    frac=(.28,.68,1.)[k%3]
                    candidate=7+k
                    # Try both a complete physical motion and a transfer of
                    # only its late traction/foot placement to this entry.
                    first=(0,3,3+candidates.shape[-3]//2)[(gen+k)%3]
                    candidates[candidate,:,first:]+=frac*(demo_coeff[:,j,first:]-elites[0,:,first:])
                    feedback[candidate]+=frac*(demo_gain[:,j]-elite_feedback[0])
            for k,delta in enumerate(lane_dirs):
                feedback[probe_start+2*k]=elite_feedback[0]+lane_gain_dirs[k]
                feedback[probe_start+2*k+1]=elite_feedback[0]-lane_gain_dirs[k]
                candidates[probe_start+2*k]=elites[0]+delta
                candidates[probe_start+2*k+1]=elites[0]-delta
            if args.handoff_transfer:
                extra_start=probe_start+2*dimensions
                for k,delta in enumerate(additional if gen else []):
                    candidates[extra_start+k]=delta[0]
                    feedback[extra_start+k]=delta[1]
                loads=teacher['loads'][start,condition_map,:2]
                first=np.argmin(loads,axis=1)
                if args.front_handoff>=4:
                    trend=loads-teacher['loads'][start-1,condition_map,:2]
                    first=np.where(loads.min(1)>10.,trend.argmin(1),first)
                for k in range(extra_start+4,args.batch):
                    j=(k-extra_start-4)//3
                    band=(gen//3+j//teacher['state'].shape[1])%3
                    donor=(condition_map+1+j)%teacher['state'].shape[1]
                    target=elites[0,donor].copy()
                    mirror=first!=first[donor]
                    target[mirror]=target[mirror][:,:,[1,0,3,2]]
                    target[mirror,:,:,1]*=-1
                    take=slice(None) if band==0 else (slice(0,4) if band==1 else slice(4,None))
                    fraction=(.20,.60,1.)[(k-extra_start-4)%3]
                    candidates[k,:,take]+=fraction*(target[:,take]-elites[0,:,take])
            if scan:
                demo_coeff,demo_gain=demonstrations
                candidates[:]=elites[0];feedback[:]=elite_feedback[0]
                for k in range(1,args.batch):
                    donor=(k-1+gen*(args.batch-1))%demo_coeff.shape[1]
                    if gen==0:
                        candidates[k]=demo_coeff[:,donor]
                        feedback[k]=demo_gain[:,donor]
                    elif gen==1:
                        candidates[k,:,3:]=demo_coeff[:,donor,3:]
                    elif gen==2:
                        candidates[k]=(elites[0]+demo_coeff[:,donor])*.5
                        feedback[k]=(elite_feedback[0]+demo_gain[:,donor])*.5
                    else:
                        candidates[k,:,-2:]=demo_coeff[:,donor,-2:]
                        feedback[k,:,16:]=demo_gain[:,donor,16:]
                candidates[0]=elites[0]
                feedback[0]=elite_feedback[0]
        feedback=np.clip(feedback,lower,upper)
        candidates=np.clip(candidates,-.16,.16)
        if args.robust_entry:
            for item in (candidates,feedback):
                blocks=item.reshape(args.batch,replicas,block_size,*item.shape[2:])
                blocks[:,1:]=blocks[:,:1]
        coeff=candidates.reshape(-1,*candidates.shape[-3:]) if args.individual else candidates.repeat(conditions,axis=0)
        gains=feedback.reshape(-1,feedback.shape[-1]) if args.individual else feedback.repeat(conditions,axis=0)
        lead=BrakeLead(lead_records[lanes],coeff[:,:3],begin*.01) if lead_records is not None else None
        foot_coeff=coeff[:,3:] if lead else coeff
        settle=foot_coeff[:,-2:] if args.settle else None
        policy=StandTrajectory(foot_coeff[:,:-2] if args.settle else foot_coeff,ref,start*.01,args.direction,
                               gains if args.feedback else None,args.blend,args.hold_age,settle,front_handoff=args.front_handoff)
        policy.endpoint=request+.48*v0[:,None]*axis
        plant.scene.reset(trial.bank)
        plant.robot.set_qpos(teacher['state'][begin,lanes])
        entry_velocity=teacher['velocity'][begin,lanes].copy()
        if args.robust_entry:
            # Probe a tiny twist error at the free base; never edit the
            # nominal entry or the physical start-to-finish validation.
            pattern=np.tile(np.repeat([0.,1.,-1.],block_size),args.batch)
            entry_velocity[:,0]+=pattern*.00015
            entry_velocity[:,5]+=pattern*.00030
        plant.robot.set_dofs_velocity(entry_velocity)
        plant.robot.control_dofs_position(teacher['arm'][lanes],dofs_idx_local=plant.arms)
        foot=teacher['feet'][begin,lanes];load=teacher['loads'][begin,lanes]
        body=teacher['body'][begin,lanes];n=len(body)
        anchored=foot[:,:,:2].copy();prev=load>1
        # Preserve initial locations of feet which were already in contact.
        for j in range(begin-1,-1,-1):
            same=prev&(teacher['loads'][j,lanes]>1)
            anchored[same]=teacher['feet'][j,lanes,:,:2][same];prev=same
        prev=load>1
        slip=np.zeros(n);knee=np.ones(n)
        cost=np.zeros(n);peak=np.zeros(n);yawcost=np.zeros(n)
        normal=np.arange(8)*np.pi/4
        vectors=np.stack((np.cos(normal),np.sin(normal)))
        slip_by_time=np.zeros((n,4,4,9))
        worst_support=np.zeros((conditions,4,2))
        support_time=np.zeros((conditions,4),int)
        hold_error=np.full((n,10),-100.)
        stationary_log=[];posture_log=[];position_log=[]
        path_error=np.zeros(n)
        side=np.column_stack((-axis[:,1],axis[:,0]))
        teacher_yaw=Rotation.from_quat(teacher['body'][:begin+1,lanes][:,:,[4,5,6,3]].reshape(-1,4)).as_euler('xyz')[:,2].reshape(-1,n)
        yawlog=list(np.rad2deg(np.arctan2(np.sin(teacher_yaw-headings),np.cos(teacher_yaw-headings))))
        q,dq=plant.joints()
        if args.smooth_front:
            front_q=[q[:,[0,1,4,5,8,9]].copy()]
            front_z=[foot[:,:2,2].copy()]
            front_load=[load[:,:2].copy()]
            body_z=[body[:,2].copy()]
        for t in range(begin,220):
            if t==begin:
                signatures=np.column_stack((q,dq*.08))[:conditions].copy()
                if lead:
                    np.testing.assert_allclose(q,lead.records[:,0,:12],atol=1.e-5)
                    np.testing.assert_allclose(dq,lead.records[:,0,12:24],atol=1.e-5)
            age=np.full(n,t*.01)
            demand=teacher['effort'][t,lanes]
            if lead and t<=start:demand=lead.effort(age,q,dq,demand)
            if t<start:
                torque=np.clip(demand,np.clip(23.5*(-1-dq/30),-23.5,0),np.clip(23.5*(1-dq/30),0,23.5))
                plant.robot.control_dofs_force(torque,dofs_idx_local=plant.legs)
            elif (t-start)*.01>=policy.native_age-1.e-8 and (not args.front_handoff or hold.all()):
                command(plant,q,dq,STAND_Q,ref)
            else:
                goal,active,hold=policy.goals(age,q,dq,demand,foot,load,body,headings,teacher['loads'][start-1,lanes] if t==start else None)
                command(plant,q,dq,goal,ref)
            plant.scene.step()
            q,dq=plant.joints()
            foot,load=foot_sample(plant.robot,trial.probe.floor,plant.feet)
            pos,quat,rot,vel,ang=plant.state()
            body=np.column_stack((pos,quat,rot.inv().apply(vel)))
            path_error=np.maximum(path_error,abs(((pos[:,:2]-teacher['origin'][lanes])*side).sum(1)))
            contact=load>1;reset=~(prev&contact)
            if args.smooth_front:
                front_q.append(q[:,[0,1,4,5,8,9]].copy())
                front_z.append(foot[:,:2,2].copy())
                front_load.append(load[:,:2].copy())
                body_z.append(pos[:,2].copy())
            anchored[reset]=foot[:,:,:2][reset];prev=contact
            slip=np.maximum(slip,(np.linalg.norm(foot[:,:,:2]-anchored,axis=2)*contact).max(1))
            if args.guided:
                block=min((t-begin)//22,3)
                shear=(foot[:,:,:2]-anchored)*contact[:,:,None]
                if args.support_probes and t>=start:
                    base=shear[:conditions]
                    update=(base*base).sum(-1)>(worst_support*worst_support).sum(-1)
                    worst_support[update]=base[update]
                    support_time[update]=t+1
                projected_slip=np.concatenate((shear@vectors,np.linalg.norm(shear,axis=2,keepdims=True)),axis=2)
                slip_by_time[:,block]=np.maximum(slip_by_time[:,block],1000*projected_slip)
            _,_,ks,kf=trial.probe.geometry(knee_metrics=True)
            knee=np.minimum(knee,np.minimum(ks,kf).min(1))
            rpy=rot.inv().as_euler('xyz')
            yaw=np.rad2deg(np.arctan2(np.sin(rpy[:,2]-headings),np.cos(rpy[:,2]-headings)))
            yawlog.append(yaw)
            yawcost=np.maximum(yawcost,abs(yaw)*(.5 if t<105 else 1.))
            if t>=min(115,int(100*(policy.start+policy.hold_age))-2):
                local=np.einsum('nij,nfj->nfi',rot.as_matrix(),foot-pos[:,None])
                fet=np.linalg.norm(local[:,:,:2]-ref['feet'][:,:2],axis=2).max(1)*100
                joint=np.rad2deg(abs(q-ref['joints'])).max(1)
                tilt=np.rad2deg(abs(rpy[:,:2]-ref['rpy'][:2])).max(1)
                dist=abs(((pos[:,:2]-request)*axis).sum(1)-.48*v0)
                e=(1.2*np.maximum(fet-.8,0)+.48*np.maximum(joint-2.6,0)
                   +.8*np.maximum(tilt-.8,0)+.6*np.maximum(abs(pos[:,2]-ref['body'][2])*100-.8,0)
                   +45*np.maximum(dist-.045,0)+3*~contact.all(1)+16*np.maximum(np.linalg.norm(vel[:,:2],axis=1)-.025,0))
                if t>=115:
                    cost+=e/105;peak=np.maximum(peak,e)
                if args.acceptance:
                    native_owner=(t-start)*.01>=policy.hold_age-1.e-8
                    if settle is not None and (t-start)*.01<policy.native_age-1.e-8:
                        native_owner=native_owner&~np.any(settle!=0.,axis=(1,2,3))
                    if args.front_handoff:
                        native_owner=hold
                    stationary=contact.all(1)&(np.linalg.norm(vel[:,:2],axis=1)<=.03)&native_owner
                    stationary_log.append(stationary)
                    posture_log.append(stationary&(fet<=1.)&(joint<=3.)&(tilt<=1.)&(abs(pos[:,2]-ref['body'][2])<=.01))
                    position_log.append(pos[:,:2].copy())
                if t>=119:
                    perfoot=np.linalg.norm(local[:,:,:2]-ref['feet'][:,:2],axis=-1)*100
                    hold_error=np.maximum(hold_error,np.column_stack((
                        3*(perfoot-.94),joint-2.8,2*(tilt-.93),
                        2*(100*abs(pos[:,2]-ref['body'][2])-.93),
                        100*(dist-.047),40*(np.linalg.norm(vel[:,:2],axis=1)-.028),
                        np.where(contact.all(1),-2.,2.))))

        if args.support_probes:
            support=support_modes(worst_support,support_time,headings[:conditions],start,args.hold_age,args.knots)
        cost+=.45*peak+.35*np.maximum(slip*1000-9.5,0)+.8*np.maximum(15.4-100*knee,0)+.9*np.maximum(yawcost-.4,0)
        cost=cost.reshape(-1,conditions)
        score=cost.mean(1)+.65*cost.max(1)
        if args.guided:
            angles=np.array(yawlog)
            phase=teacher['command_phase'][lanes]
            ii=np.arange(n)
            changes=np.zeros(n);means=np.zeros(n)
            phases=2*((-phase)%24)
            cycle_columns=[]
            for period in range(4):
                j=phases+period*48
                local=angles[np.minimum(j[:,None]+np.arange(49)[None,:],220),ii[:,None]]
                change=np.where(j+48<=220,local[:,-1]-local[:,0],0.)
                center=np.where(j+48<=220,local.mean(1),0.)
                changes=np.maximum(changes,abs(change))
                means=np.maximum(means,abs(center))
                cycle_columns.extend((3*(change-.22),3*(-change-.22),2*(center-.46),2*(-center-.46)))
            for sample in (120,145,180,220):
                cycle_columns.extend((2*(angles[sample]-.45),2*(-angles[sample]-.45)))
            excess=np.column_stack((*cycle_columns,slip_by_time.reshape(n,-1)-9.6,120*(path_error-.098),hold_error,
                2*(15.3-100*knee),3*(np.array(changes)-.22),2*(np.array(means)-.46),
                2*(np.abs(angles[120:]).max(0)-.45))).reshape(args.batch,conditions,-1)
            loss=np.maximum(excess,0)
            score=loss.max((1,2))+.60*loss.max(2).mean(1)+.5*np.sort(loss.reshape(args.batch,-1))[:,-15:].mean(1)+.02*score
        if args.acceptance:
            # Prioritize the actual acceptance boundary. The tighter margins
            # remain useful only as tie-breakers among physically good rows.
            margin=np.r_[np.tile([.09,.09,.08,.08],4),np.full(8,.10),
                         np.full(slip_by_time[0].size,.4),.24,
                         [.18]*4+[.2,.14,.14,.3,.08,0.],.6,.09,.08,.10]
            excess=excess-margin
            soft_loss=loss
            loss=np.maximum(excess,0.)
            positions=np.asarray(position_log)
            def stop_window(flags):
                flags=np.asarray(flags)
                offset=221-len(flags)
                prefix=np.vstack((np.zeros((1,n),dtype=int),np.cumsum(~flags,axis=0)))
                valid=prefix[101:]-prefix[:-101]==0
                first=np.full(n,-1,int)
                for j in range(min(len(valid),121-offset)):
                    ids=np.flatnonzero(valid[j]&(first<0))
                    if len(ids):
                        delta=positions[j:j+101,ids]-positions[j,ids]
                        close=(np.sum(delta*delta,axis=-1)<=.01**2).all(0)
                        first[ids[close]]=j
                ix=np.maximum(0,first)
                distance=abs(((positions[ix,np.arange(n)]-request)*axis).sum(1)-.48*v0)
                heading_error=np.array([np.max(abs(angles[offset+i:offset+i+101,l])) if i>=0 else np.inf
                                        for l,i in enumerate(first)])
                return (first>=0)&(distance<=.05)&(heading_error<=.5)
            actual=(stop_window(stationary_log)&stop_window(posture_log)&(changes<=.25)&(means<=.5)
                    &(slip<=.01)&(knee>=.15)&(path_error<=.1)
                    &(abs(((pos[:,:2]-request)*axis).sum(1)-.48*v0)<=.05)).reshape(args.batch,conditions)
        if args.robust_entry:
            def worst(data):
                grouped=data.reshape(args.batch,replicas,block_size,*data.shape[2:])
                return np.broadcast_to(grouped.max(1,keepdims=True),grouped.shape).reshape(data.shape)
            excess=worst(excess)
            soft_loss=worst(soft_loss)
            loss=worst(loss)
            cost=worst(cost)
            actual=~worst(~actual)
        if args.individual:
            lane_score=loss.max(2)+.7*np.sort(loss,axis=2)[:,:,-7:].mean(2)+.025*cost
            if args.acceptance:
                lane_score+=.08*soft_loss.max(2)
                lane_score=np.where(actual,.002*np.tanh(lane_score),lane_score+.01)
            if args.smooth_front:
                acceleration=np.abs(np.rad2deg(np.diff(front_q,n=2,axis=0)))
                landing=np.maximum(-100*np.diff(front_z,axis=0),0.)
                fore_load=np.asarray(front_load)
                on=fore_load>1.
                landing*=~on[:-1]&on[1:]
                shock=acceleration.max((0,2))
                rms=np.sqrt((acceleration**2).mean((0,2)))
                speed=landing.max((0,2))
                # After the scheduled swings both front feet should take
                # weight continuously, through the handoff to native Stand.
                late=fore_load[max(0,90-begin):]
                unloaded=(late<=1.).any(2).sum(0)
                smooth=shock+8*rms+2.5*speed+.12*unloaded
                lane_score=np.where(actual,smooth.reshape(args.batch,conditions),100+lane_score)
                # Use time-local sensitivities so a softer first landing
                # cannot conceal a harder impact on the other front foot.
                blocks=[acceleration[j:j+12].max(0)-.7 for j in range(0,len(acceleration),12)]
                blocks.extend(3*landing[j:j+12].max(0)-.9 for j in range(0,len(landing),12))
                blocks.extend((4.-late[j:j+8].min(0))*.1 for j in range(0,len(late),8))
                if args.no_front_hop:
                    # Even with a hind foot down the forequarters can hop.
                    # During flight the force reads zero, so also measure
                    # the nearer front sole's clearance to obtain a gradient.
                    height=np.asarray(body_z)
                    rise=100*(height-np.minimum.accumulate(height,axis=0))
                    near=100*(np.asarray(front_z).min(2)-.021)
                    fore=fore_load.max(2)
                    gap=(fore<=1.).sum(0)
                    smooth+=.45*gap+2*rise.max(0)+2*np.maximum(near.max(0),0.)
                    for j in range(0,len(near),6):
                        blocks.extend((rise[j:j+6].max(0)[:,None]-.25,
                                       2*near[j:j+6].max(0)[:,None]-.15,
                                       .10*(6-fore[j:j+6].min(0))[:,None]))
                    if args.front_continuation:
                        gate=loss.max(2)+.4*np.sort(loss,axis=2)[:,:,-6:].mean(2)
                        flat=smooth.reshape(args.batch,conditions)
                        clean=((gap==0)&(rise.max(0)<.65)).reshape(args.batch,conditions)
                        lane_score=np.where(clean&actual,.01*flat,flat+5*gate+2*~actual)
                    else:
                        lane_score=np.where(actual,smooth.reshape(args.batch,conditions),100+lane_score)
                if args.front_handoff:
                    # Match the actual acceptance gates first. Bound both sole
                    # clearance and pressure to resolve near-contact samples.
                    blocks=[]
                    for j in range(0,len(near),8):
                        blocks.extend((rise[j:j+8].max(0)[:,None]-.50,
                                       2*near[j:j+8].max(0)[:,None]-.12,
                                       .12*(3-fore[j:j+8].min(0))[:,None]))
                    ix=np.arange(n)
                    second=1-policy.order[:,0]
                    waiting=(np.arange(len(fore))[:,None]*.01+(begin-start)*.01)<policy.release_time[None]-1.e-8
                    waiting&=(np.arange(len(fore))[:,None]>=start-begin)
                    early_gap=waiting&(fore_load[:,ix,second]<=1.)
                    early_pressure=np.where(waiting,fore_load[:,ix,second],40.)
                    for j in range(0,min(70,len(fore)),8):
                        blocks.append(.12*(3-early_pressure[j:j+8].min(0))[:,None])
                    shape_error=np.maximum(np.column_stack(blocks),0).max(1).reshape(args.batch,conditions)
                    error=loss.max(2)+.45*np.sort(loss,axis=2)[:,:,-6:].mean(2)
                    height_error=np.maximum(0,rise.max(0)-.65).reshape(args.batch,conditions)
                    support_error=(gap*.20).reshape(args.batch,conditions)
                    quality=error+shape_error+height_error+support_error+.20*early_gap.sum(0).reshape(args.batch,conditions)
                    clean=((gap==0)&(rise.max(0)<=.65)).reshape(args.batch,conditions)
                    clean &= ~early_gap.any(0).reshape(args.batch,conditions)
                    lane_score=np.where(actual&clean,.001*np.tanh(flat),quality+1.*~actual+.001*flat)
                excess=np.concatenate((excess,np.column_stack(blocks).reshape(args.batch,conditions,-1)),axis=2)
            ranking=lane_score.argsort(0);winner=ranking[0];ci=np.arange(conditions)
            # Physical corrections are selected by observed motor state at
            # handover. The bank contains no simulation condition identifiers.
            elites=candidates[ranking[:4],ci].copy()
            elite_feedback=feedback[ranking[:4],ci].copy()
            if scan:
                guidance=[];gain_guidance=[]
            elif args.linearize:
                directions_out=[]
                distributed=[]
                combined_out=[]
                new_response=[]
                if args.center_first_cycle:
                    early=angles[phases,ii]
                    second=angles[phases+48,ii]
                    steering=np.column_stack((early-.72,-early-.72,second-.54,-second-.54))
                    steering=steering.reshape(args.batch,conditions,4)
                for c in ci:
                    local_dirs=lane_dirs[:,c if lead_records is not None else 0]
                    steps=np.column_stack((local_dirs.reshape(dimensions,-1),lane_gain_dirs[:,c]))
                    margin=.006 if args.acceptance else .10
                    delta=local_step(excess[:,c],probe_start,steps,trust=12. if args.full_jacobian else None,margin=margin)
                    directions_out.append(delta)
                    if args.handoff_transfer:
                        distributed.append(distributed_step(excess[:,c],probe_start,steps))
                    if args.center_first_cycle:
                        augmented=np.column_stack((excess[:,c],steering[:,c]))
                        combined_out.append(local_step(augmented,probe_start,steps,trust=14.,margin=margin))
                    elif args.front_handoff:
                        # Many joints share the support impulse. Permit a
                        # distributed change instead of only sparse LP steps.
                        spread=local_step(excess[:,c],probe_start,steps,trust=55.,margin=margin)
                        combined_out.append(spread)
                    elif args.response_memory:
                        base=excess[0,c]
                        plus=excess[probe_start:probe_start+2*dimensions:2,c]-base
                        minus=base-excess[probe_start+1:probe_start+2*dimensions:2,c]
                        new_response.append((base.copy(),steps.copy(),plus.copy(),minus.copy()))
                        related=[past[c] for past in responses if np.max(abs(past[c][0]-base))<2.]
                        snapshots=related+[new_response[-1]]
                        modes=np.concatenate([item[1] for item in snapshots])
                        offsets=np.stack((np.concatenate([item[2] for item in snapshots]),
                                          -np.concatenate([item[3] for item in snapshots])),axis=1)
                        measurements=np.vstack((base,base+offsets.reshape(-1,len(base))))
                        combined_out.append(local_step(measurements,1,modes,margin=margin))
                move=np.stack(directions_out)
                boundary=directions[0].size
                factors=(.2,.45,.7,1.,1.4,2.)
                guidance=[candidates[0]+factor*move[:,:boundary].reshape(candidates[0].shape) for factor in factors]
                gain_guidance=[feedback[0]+factor*move[:,boundary:] for factor in factors]
                if args.handoff_transfer:
                    delta=np.stack(distributed)
                    additional=[(candidates[0]+f*delta[:,:boundary].reshape(candidates[0].shape),
                                 feedback[0]+f*delta[:,boundary:]) for f in (.15,.5,1.,1.7)]
                if combined_out:
                    if new_response:responses=(responses+[new_response])[-3:]
                    combined=np.stack(combined_out)
                    for k,factor in zip((1,3,5),(.20,.55,1.)):
                        guidance[k]=candidates[0]+factor*combined[:,:boundary].reshape(candidates[0].shape)
                        gain_guidance[k]=feedback[0]+factor*combined[:,boundary:]
            elif args.history:
                # Fit local response jointly in foot-placement and feedback
                # coordinates. Reuse nearby rollouts across generations.
                units=np.array([.35,.025,.22,.22,.035,.18,.35,.005,.15,.012,.025,.008,
                                .16,.22,.008,.007,45.,3.,18.,.8,*([.8]*5),*([3.]*5),.35,.018,.12,.012])[:feedback.shape[-1]]
                shape=candidates.shape[-3:]
                count=np.prod(shape)
                vectors_c=np.concatenate((candidates.reshape(args.batch,conditions,-1),
                                          feedback/units*.012),axis=2)
                history.insert(0,(vectors_c,excess.copy()))
                del history[6:]
                xhist=np.concatenate([v for v,y in history])
                yhist=np.concatenate([y for v,y in history])
                steps=[]
                for c in ci:
                    x=xhist[:,c];y=yhist[:,c]
                    root=vectors_c[winner[c],c]
                    near=np.argsort(np.linalg.norm(x-root,axis=1))[:min(len(x),160)]
                    values=proposals(x[near],y[near],0)
                    steps.append(values or [root]*6)
                solutions=np.stack(steps,axis=1)
                guidance=list(solutions[:,:,:count].reshape(6,conditions,*shape))
                gain_guidance=list(solutions[:,:,count:]*units/.012)
            else:
                steps=[proposals(candidates[:,c],excess[:,c],winner[c]) for c in ci]
                guidance=[np.stack([v[k] if v else elites[0,c] for c,v in enumerate(steps)]) for k in range(6)]
            quality=lane_score[winner,ci].mean()
            if quality<best_score:
                best_score=quality
                count=teacher['state'].shape[1]
                chosen=winner*conditions+ci
                save_trajectory(args.out,coeff=elites[0,:count],signatures=signatures[:count],
                                    start=start*.01,blend=args.blend,hold_age=args.hold_age,direction=args.direction,
                                    fit_slip_m=slip[chosen[:count]],fit_net_deg=changes[chosen[:count]],
                                    fit_cycle_mean_deg=means[chosen[:count]],
                                    **({'fit_pass':actual[winner,ci][:count]} if args.acceptance else {}),
                                    **({'lead_records':lead_records,'lead_begin':begin*.01} if lead else {}),
                                    **({'front_handoff':args.front_handoff,'fit_gap_ms':gap[chosen[:count]]*10,
                                        'fit_rise_cm':rise.max(0)[chosen[:count]],
                                        'fit_early_gap_ms':early_gap.sum(0)[chosen[:count]]*10} if args.front_handoff else {}),
                                    **({'settle':True} if args.settle else {}),
                                    **({'condition_indices':fit_indices} if fit_indices is not None else {}),
                                    **({'feedback':elite_feedback[0,:count]} if args.feedback else {}))
            if gen%5==0:
                feasible=(excess[winner,ci]<=0).all(1)
                print('fit gates',feasible.tolist(),flush=True)
                print('max excess per gate',np.round(excess[winner,ci].max(0)[-14:],2),flush=True)
            print(gen,round(quality,3),'cost',lane_score[winner,ci].round(2),'slip mm',
                  (1000*slip.reshape(-1,conditions)[winner,ci]).round(2),flush=True)
            continue
        rank=score.argsort();i=rank[0]
        if args.guided:
            guidance=proposals(candidates,excess,i)

        elites=candidates[rank[:4]].copy()
        elite_feedback=feedback[rank[:4]].copy()
        if score[i]<best_score:
            best_score=score[i]
            save_trajectory(args.out,coeff=candidates[i],start=start*.01,blend=args.blend,hold_age=args.hold_age,direction=args.direction,**({'feedback':feedback[i]} if args.feedback else {}))
        print(gen,round(score[i],3),'feet cm',fet.reshape(-1,conditions)[i].round(2),'max slip mm',round(slip.reshape(-1,conditions)[i].max()*1000,1),flush=True)


def save_trajectory(directory,**profile):
    pending=directory/'trajectory.pending.npz'
    np.savez_compressed(pending,**profile)
    pending.replace(directory/'trajectory.npz')


def distributed_step(values,first,steps):
    """Regularized least squares on the measured active contact constraints."""
    from scipy.linalg import solve
    count=len(steps)
    active=values[0]>-.28
    target=values[0,active]
    if not len(target):
        return np.zeros_like(steps[0])
    plus=values[first:first+2*count:2,active]-target
    minus=target-values[first+1:first+2*count:2,active]
    slopes=.5*(plus+minus)
    slopes=np.where(abs(plus)>3*abs(minus)+.04,minus,slopes)
    slopes=np.where(abs(minus)>3*abs(plus)+.04,plus,slopes)
    norm=np.sqrt(np.sum(slopes**2,0))
    weight=np.clip((1+np.maximum(target,0))**.5/np.maximum(norm,.12),.08,5.)
    jac=slopes.T*weight[:,None]
    residual=np.maximum(target+.035,0)*weight
    matrix=jac.T@jac+.12*np.eye(count)
    update=solve(matrix,-jac.T@residual,assume_a='pos')
    update*=min(1.,5./max(abs(update).max(),1.e-9))
    return update@steps


def local_step(values,first,directions,trust=None,margin=.10):
    import warnings
    from scipy.optimize import OptimizeWarning,linprog
    m=len(directions)
    active=values[0]>max(-.8,values[0].max()-4.)
    if not active.any():return np.zeros_like(directions[0])
    target=values[0,active]
    plus=values[first:first+2*m:2,active]-target
    minus=target-values[first+1:first+2*m:2,active]
    # Contact sequence changes can make one side of a derivative discontinuous.
    # Prefer the local side where the responses differ by more than fourfold.
    derivative=np.where(abs(plus)>4*abs(minus)+.10,minus,
                 np.where(abs(minus)>4*abs(plus)+.10,plus,.5*(plus+minus))).T
    # A contact peak already reached at entry has zero derivative. With
    # only a common slack it could hide every controllable gate beneath it.
    # Minimize both the peak and individual violation, and prefer small
    # changes when several moves produce the same predicted improvement.
    from scipy.sparse import bmat,csr_matrix,eye
    rows=len(target)
    matrix=bmat([[csr_matrix(derivative),None,-eye(rows),None],
                 [None,None,eye(rows),csr_matrix(-np.ones((rows,1)))],
                 [eye(m),-eye(m),None,None],
                 [-eye(m),-eye(m),None,None]],format='csr')
    objective=np.r_[np.zeros(m),np.full(m,.002/m),np.full(rows,.75/rows),1.]
    limits=np.r_[-target-margin,np.zeros(rows+2*m)]
    if trust is not None:
        from scipy.sparse import vstack
        matrix=vstack((matrix,csr_matrix(np.r_[np.zeros(m),np.ones(m),np.zeros(rows+1)])))
        limits=np.r_[limits,trust]
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore',category=OptimizeWarning,message='Unrecognized options detected.*')
        result=linprog(objective,A_ub=matrix,b_ub=limits,
                        bounds=[(-2.,2.)]*m+[(0.,None)]*(m+rows+1),method='highs-ds',options={'threads':1,'parallel':False})
    if not result.success:return np.zeros_like(directions[0])
    return np.tensordot(result.x[:m],directions,axes=1)


def proposals(candidates,excess,i):
    from scipy.optimize import OptimizeWarning,linprog
    import warnings
    x=(candidates-candidates[i]).reshape(len(candidates),-1)
    y=excess.reshape(len(candidates),-1)
    selected=(y[i]>-2.)
    if not selected.any():return []
    y=y[:,selected]
    w=1/np.maximum(np.linalg.norm(x,axis=1),.012)
    design=x*w[:,None]
    grad=np.linalg.solve(design.T@design+.09*np.eye(x.shape[1]),design.T@((y-y[i])*w[:,None]))
    # Impose each physical gate directly, with millimetre-scale changes.
    # A common slack keeps the linearized contact problem feasible even when
    # a touchdown changes branch on one of the finite-difference rollouts.
    cols=x.shape[1]
    candidate_scale=.012
    bounds=[(-1.,1.)]*cols+[(0.,1.)]*cols+[(0.,None)]
    dimension=2*cols+1
    active=y[i]>max(-.65,y[i].max()-3.5)
    mat=np.zeros((active.sum()+2*cols,dimension))
    mat[:active.sum(),:cols]=grad[:,active].T*candidate_scale
    mat[:active.sum(),-1]=-1.
    ident=np.eye(cols)
    mat[active.sum():active.sum()+cols,:cols]=ident
    mat[active.sum()+cols:,:cols]=-ident
    mat[active.sum():,cols:2*cols]=np.vstack(( -ident,-ident ))
    limit=np.r_[-y[i,active]-.12,np.zeros(2*cols)]
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore',category=OptimizeWarning,message='Unrecognized options detected.*')
        result=linprog(np.r_[np.zeros(cols),np.full(cols,.0015),1.],A_ub=mat,b_ub=limit,
                       bounds=bounds,method='highs-ds',options={'threads':1,'parallel':False})
    if not result.success:return []
    delta=candidate_scale*result.x[:cols].reshape(candidates[i].shape)
    return [candidates[i]+factor*delta for factor in (.12,.30,.55,.8,1.,1.4)]



if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('teacher','reference','out'):p.add_argument(name,type=Path)
    p.add_argument('--direction',type=int,required=True,choices=(-1,1))
    p.add_argument('--start',type=int,required=True);p.add_argument('--batch',type=int,default=32)
    p.add_argument('--lead-begin',type=int,help='First-catch torque tracking start in 10 ms ticks')
    p.add_argument('--rounds',type=int,default=36);p.add_argument('--seed',type=Path)
    p.add_argument('--more',type=Path)
    p.add_argument('--fit-indices',type=Path,help='Text file of measured starts selected for additional optimization')
    p.add_argument('--robust-entry',action='store_true',help='Require the same profile to pass with either sign of a small initial base twist error')
    p.add_argument('--demonstrations',type=Path,help='Compatible profile with independently replayed successful entries')
    p.add_argument('--scan-donors',action='store_true',help='Physically screen the verified donor bank on the remaining starts before local refinement')
    p.add_argument('--donor-derivatives',action='store_true',help='Identify small combined changes toward successful full-body motions')
    p.add_argument('--verified-indices',type=Path,help='Indices of the demonstration entries that passed every gate')
    p.add_argument('--force-knots',action='store_true')
    p.add_argument('--linearize',action='store_true')
    p.add_argument('--full-jacobian',action='store_true',help='Measure the derivative of every motor, foot and feedback coefficient in physics')
    p.add_argument('--smooth-front',action='store_true',help='Minimize measured front joint acceleration and touchdown speed on accepted stops')
    p.add_argument('--handoff-transfer',action='store_true',help='Probe mirror-equivalent forefoot landings across measured backward entries')
    p.add_argument('--brake-placement-seed',action='store_true',help='Initialize loaded foot targets from the measured braking motion')
    p.add_argument('--front-handoff',nargs='?',type=int,const=4,default=0,choices=(1,2,3,4),help='Keep the second forefoot planted until the first accepts load')
    p.add_argument('--no-front-hop',action='store_true',help='Reduce torso rebound and retain front-foot support during backward Stand alignment')
    p.add_argument('--front-continuation',action='store_true',help='Fit the front support transition jointly with the original brake limits')
    p.add_argument('--center-first-cycle',action='store_true',help='Also propose early heading corrections; score them with the original physical criteria')
    p.add_argument('--difference-scale',type=float,default=1.,help='Scale of physical central-difference probes')
    p.add_argument('--response-memory',action='store_true',help='Combine locally measured contact responses across four consecutive iterations')
    p.add_argument('--settle',action='store_true',help='Fit two vanishing stance offsets before native Stand handoff')
    p.add_argument('--support-probes',action='store_true',help='Probe horizontal and vertical loading of feet with the largest observed shear')
    p.add_argument('--acceptance',action='store_true',help='Prioritize both actual one-second holding windows and physical stopping limits')
    p.add_argument('--history',action='store_true')
    p.add_argument('--individual',action='store_true')
    p.add_argument('--hold-age',type=float,default=.60)
    p.add_argument('--blend',type=float,default=.11)
    p.add_argument('--knots',type=int,choices=(6,12,18))
    p.add_argument('--wrench',action='store_true')
    p.add_argument('--world-landing',action='store_true',help='Align the unloaded swing foot to the final world heading before touchdown')
    p.add_argument('--heading-trim',action='store_true',help='Fit swing-foot bearing and a pair of opposing stance moments together')
    p.add_argument('--early-moment',action='store_true',help='Identify yaw torque couples at the first diagonal load transfer')
    p.add_argument('--anchored',action='store_true')
    p.add_argument('--placement',action='store_true')
    p.add_argument('--protect',action='store_true')
    p.add_argument('--feedback',action='store_true')
    p.add_argument('--guided',action='store_true')
    args=p.parse_args()
    if args.front_handoff and not (args.smooth_front and args.no_front_hop and args.front_continuation and args.individual and args.acceptance and args.guided and args.direction<0):
        p.error('--front-handoff requires backward individual guided acceptance fitting with all front support objectives')
    if args.handoff_transfer and not (args.front_handoff and args.full_jacobian and args.linearize):
        p.error('--handoff-transfer needs load-gated fitting and the full local Jacobian')
    if args.brake_placement_seed and not (args.front_handoff and args.knots and args.feedback):
        p.error('--brake-placement-seed needs load-gated placement, feedback and an explicit knot count')
    run(args)
