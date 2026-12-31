"""One Home lateral gait, fitted on left travel and reflected for right travel."""
import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

import go2_flat_ab as ab
from go2_cts_batch import foot_sample
from go2_cts_rollout import Plant
from go2_cts_half_stride_ppo import mirror
from go2_stop28 import EVIDENCE, leg_angles
from go2_loop_gait_metrics import FloorProbe
from go2_stand_trajectory import STAND_Q, command

DT=.01
PERIOD=.48
SPEED=.35
STAND=EVIDENCE/'curated/planning/go2_home_loaded_stand.npz'
LEFT_PROFILE=EVIDENCE/'curated/planning/go2_home_lateral_35.npz'


def ramp_distance(t,width):
    u=np.clip(t/width,0,1)
    return width*(u**3-.5*u**4)+np.maximum(t-width,0)


def distance(t,stop):
    return SPEED*(ramp_distance(t,.48)-ramp_distance(t-stop,.72))


def walking_height(t,stop,params):
    up=np.clip(t/.44,0,1);down=np.clip((stop+.85-t)/.50,0,1)
    height=params[:,6] if params.shape[1]>6 else np.zeros(len(params))
    return height*up**2*(3-2*up)*down**2*(3-2*down)


def left_goal(t,stop,ref,feedback,params):
    """A full leftward cycle. Place each diagonal at its next stance midpoint."""
    height,duty,xy_gain,v_gain,yaw_gain,rate_gain=params[:,:6].T
    phase=np.array([0.,.5,.5,0.])
    swing=PERIOD*(1-duty[:,None])
    start=(np.floor(t/PERIOD-phase+1.e-9)+phase)*PERIOD
    progress=np.clip((t-start)/swing,0,1)
    blend=progress**2*(3-2*progress)
    next_mid=start+(PERIOD+swing)/2
    target=np.where(start>=0,distance(next_mid,stop),0)
    prior=np.where(start>=PERIOD-1.e-8,distance(next_mid-PERIOD,stop),0)
    travel=prior+(target-prior)*blend-distance(t,stop)
    lift=np.sin(np.pi*progress)**2*height[:,None]*np.clip((target-prior)/.025,0,1)
    foot=np.broadcast_to(ref['feet'],(len(params),4,3)).copy()
    foot[:,:,1]+=travel
    elevated=walking_height(t,stop,params)
    foot[:,:,2]+=lift-elevated[:,None]
    err,vel,yaw,omega=feedback
    fade=np.clip((stop+.96-t)/.24,0,1)*np.clip(t/.10,0,1)
    foot[:,:,:2]+=fade*np.clip(xy_gain[:,None]*err+v_gain[:,None]*vel,-.10,.10)[:,None]
    angle=fade*np.clip(yaw_gain*yaw+rate_gain*omega,-.18,.18)
    foot[:,:,0]-=angle[:,None]*ref['feet'][:,1]
    foot[:,:,1]+=angle[:,None]*ref['feet'][:,0]
    return STAND_Q[ab.LEG_ORDER]+(leg_angles(foot)-leg_angles(ref['feet'])).reshape(-1,12)


def motor_goal(t,stop,ref,params,sign,position,velocity,yaw,yaw_rate):
    """Reflect measured polar/axial components into the left controller's frame."""
    xy=position.copy()
    v=velocity.copy()
    xy[:,1]=sign*xy[:,1]-distance(t,stop)
    vref=(distance(t+.0001,stop)-distance(t-.0001,stop))/.0002
    v[:,1]=sign*v[:,1]-vref
    goal=left_goal(t,stop,ref,(xy,v,yaw*sign,yaw_rate*sign),params)
    goal[sign<0]=mirror(goal[sign<0])
    return goal[:,ab.JOINT_ORDER]


def support_effort(q,feet,pos,rotation,load,weight,center_offset,accel,moment):
    """Distribute a trunk wrench to the scheduled stance feet through leg Jacobians."""
    n=len(q)
    lever=feet-pos[:,None]-rotation.inv().apply(center_offset)[:,None]
    rx,ry,rz=lever.transpose(2,0,1)
    zeros=np.zeros_like(rx)
    skew=np.stack((zeros,-rz,ry,rz,zeros,-rx,-ry,rx,zeros),axis=-1).reshape(n,4,3,3)
    eye=np.broadcast_to(np.eye(3),skew.shape)
    matrix=np.concatenate((eye,skew),axis=2).transpose(0,2,1,3).reshape(n,6,12)
    weights=np.repeat(weight,3,axis=1)
    weighted=matrix*weights[:,None]
    gram=weighted@matrix.transpose(0,2,1)+np.diag([.015,.015,.003,.001,.001,.002])
    wrench=np.column_stack((accel*load[:,None]/9.81,moment))
    dual=np.linalg.solve(gram,wrench[:,:,None])
    reaction=(weighted.transpose(0,2,1)@dual).reshape(n,4,3)
    reaction[:,:,2]=np.clip(reaction[:,:,2],0,230)
    friction=np.minimum(1.,.65*reaction[:,:,2]/np.maximum(np.linalg.norm(reaction[:,:,:2],axis=2),1e-8))
    reaction[:,:,:2]*=friction[:,:,None]
    force=-np.einsum('nij,nfj->nfi',rotation.as_matrix(),reaction)
    hip,thigh,calf=q[:,ab.LEG_ORDER].reshape(n,4,3).transpose(2,0,1)
    fx,fy,fz=force.transpose(2,0,1)
    depth=.213*(np.cos(thigh)+np.cos(thigh+calf))
    reach=-.213*(np.sin(thigh)+np.sin(thigh+calf))
    lateral=.0955*np.array([1,-1,1,-1])
    tau=np.stack(((depth*np.cos(hip)-lateral*np.sin(hip))*fy+(lateral*np.cos(hip)+depth*np.sin(hip))*fz,
                  -depth*fx+reach*(np.sin(hip)*fy-np.cos(hip)*fz),
                  -.213*np.cos(thigh+calf)*fx-.213*np.sin(thigh+calf)*(np.sin(hip)*fy-np.cos(hip)*fz)),axis=-1)
    return tau.reshape(n,12)[:,ab.JOINT_ORDER]


class LateralGait:
    """Shared start, periodic sidestep, braking and Stand at a 100 Hz motor tick."""

    def __init__(self,ref,params,sign,axis,side,mass_weight,offset):
        self.ref=ref
        self.params=params
        self.sign=sign
        self.axis=axis
        self.side=side
        self.mass_weight=mass_weight
        self.offset=offset
        self.previous_goal=np.tile(STAND_Q,(len(sign),1))
        self.filtered_rate=np.zeros_like(self.previous_goal)
        self.integral_yaw=np.zeros(len(sign))

    def step(self,t,stop,pos,rot,world_v,omega,q,feet,load,rpy,state_in_path):
        ref,params,sign=self.ref,self.params,self.sign
        x,y,vx,vy,yaw=state_in_path
        goal=motor_goal(t,stop,ref,params,sign,np.column_stack((x,y*sign)),
                        np.column_stack((vx,vy*sign)),yaw*sign,omega[:,2])
        # Velocity feedforward and centroidal support effort fade into native Stand.
        vref=(distance(t+.0001,stop)-distance(t-.0001,stop))/.0002
        envelope=np.clip((stop+1.03-t)/.20,0,1)*np.clip(t/.09,0,1)
        phase=np.mod(t/PERIOD-np.array([0.,.5,.5,0.]),1.)
        fraction=np.clip(phase/(1-params[:,1,None]),0,1)
        weight=1-np.clip(np.sin(np.pi*fraction)*6,0,1)
        weight[sign<0]=weight[sign<0][:,[1,0,3,2]]
        bearing=np.clip(load/23.,0,1)
        share=params[:,7,None]
        weight=(1-share)*weight+share*bearing
        forward_acc=np.clip(-23*x-6*vx,-4,4)
        lateral_acc=np.clip(23*(distance(t,stop)-y)+6*(vref-vy),-4,4)
        acc_xy=forward_acc[:,None]*self.axis+lateral_acc[:,None]*self.side*sign[:,None]
        acc=np.column_stack((acc_xy,9.81+95*(ref['body'][2]+walking_height(t,stop,params)-pos[:,2])-10*world_v[:,2]))
        self.integral_yaw=np.clip(self.integral_yaw+DT*yaw,-.22,.22)
        moment_local=np.column_stack((-65*(rpy[:,0]-sign*ref['rpy'][0])-6*omega[:,0],
                                      -75*(rpy[:,1]-ref['rpy'][1])-7*omega[:,1],
                                      -(params[:,8]*yaw+85*self.integral_yaw)*sign-9*omega[:,2]))
        if params.shape[1]>10:
            # Separate the first load transfer and the final two landings from
            # the periodic yaw moment. All coefficients are fitted on left travel.
            phase=2*np.pi*t/PERIOD
            pattern=params[:,10]+params[:,11]*np.sin(phase)+params[:,12]*np.cos(phase)
            entry=np.clip(1-t/.72,0,1)
            brake=np.clip((t-stop)/.24,0,1)
            moment_local[:,2]+=sign*(pattern+entry*(params[:,13]+params[:,14]*np.sin(phase))
                                    +brake*(params[:,15]+params[:,16]*np.sin(phase)))
        effort=support_effort(q,feet,pos,rot,self.mass_weight,weight,self.offset,acc,rot.inv().apply(moment_local))
        rate=np.clip((goal-self.previous_goal)/DT,-8,8)
        self.filtered_rate+=.45*(rate-self.filtered_rate)
        self.previous_goal=goal.copy()
        preload=ref['joints']-STAND_Q
        preload=.5*(preload+mirror(preload[ab.LEG_ORDER])[ab.JOINT_ORDER])
        goal+=envelope*(preload+(effort+ref['kd']*params[:,9,None]*self.filtered_rate)/ref['kp'])
        if t>=stop+1.03-1.e-8:
            np.testing.assert_allclose(goal,np.broadcast_to(STAND_Q,goal.shape),atol=1.e-8,rtol=0)
            goal[:]=STAND_Q
        return goal


def evaluate(plant,params,sign,cycles,out=None,residuals=None,stand_ticks=150):
    n=len(params)
    ref=dict(np.load(STAND))
    plant.reset()
    qstand=np.broadcast_to(STAND_Q,(n,12))
    for method,key in [(plant.robot.set_dofs_kp,'kp'),(plant.robot.set_dofs_kv,'kd')]:
        method(ref[key],dofs_idx_local=plant.legs)
    static_load=[]
    for tick in range(stand_ticks):
        q,dq=plant.joints()
        command(plant,q,dq,qstand,ref)
        plant.scene.step()
        if tick>=stand_ticks-25:static_load.append(foot_sample(plant.robot,plant.scene.entities[0],plant.feet)[1])
    origin,quat,rotation,_,_=plant.state()
    weights=np.mean(static_load,axis=0)
    mass_weight=weights.sum(1)
    footprints0,_=foot_sample(plant.robot,plant.scene.entities[0],plant.feet)
    offset=rotation.apply((footprints0*weights[:,:,None]).sum(1)/mass_weight[:,None]-origin)
    offset[:,2]=0.
    heading=rotation.inv().as_euler('xyz')[:,2]
    axis=np.stack((np.cos(heading),np.sin(heading)),1)
    side=axis[:,::-1]*[-1,1]
    policy=LateralGait(ref,params,sign,axis,side,mass_weight,offset)
    stop=cycles*PERIOD
    probe=FloorProbe(plant)
    knee=np.full(n,np.inf); slip=np.zeros(n); peak_contact=np.zeros(n)
    total=round((stop+2.2)/DT)
    states=[]; contacts=[]; joints=[]; footprints=[]; poses=[]; rotations=[]
    for tick in range(total+1):
        t=tick*DT
        pos,quat,rot,vel,omega=plant.state()
        q,dq=plant.joints()
        world_v=rot.inv().apply(vel)
        delta=pos[:,:2]-origin[:,:2]
        x=(delta*axis).sum(1);y=(delta*side).sum(1)*sign
        vx=(world_v[:,:2]*axis).sum(1);vy=(world_v[:,:2]*side).sum(1)*sign
        rpy=rot.inv().as_euler('xyz')
        yaw=np.arctan2(np.sin(rpy[:,2]-heading),np.cos(rpy[:,2]-heading))*sign
        feet,load=foot_sample(plant.robot,plant.scene.entities[0],plant.feet)
        if tick>=round(stop/DT):
            contact=load>1
            if tick==round(stop/DT):
                anchor=feet[:,:,:2].copy();previous=contact.copy()
            renew=~(previous&contact)
            anchor[renew]=feet[:,:,:2][renew]
            slip=np.maximum(slip,(np.linalg.norm(feet[:,:,:2]-anchor,axis=2)*contact).max(1))
            previous=contact
        _,_,sole,floor=probe.geometry(knee_metrics=True)
        knee=np.minimum(knee,np.minimum(sole,floor).min(1))
        _,force=probe.contacts()
        peak_contact=np.maximum(peak_contact,force)
        state_in_path=(x,y,vx,vy,yaw)
        states.append(np.column_stack((*state_in_path,pos[:,2],rpy[:,:2])))
        contacts.append(load)
        if tick>=round(stop/DT):
            footprints.append(np.einsum('nij,nfj->nfi',rot.as_matrix(),feet-pos[:,None]))
            joints.append(q)
        if out and tick%2==0:
            poses.append(plant.robot.get_links_pos().cpu().numpy().copy())
            rotations.append(plant.robot.get_links_quat().cpu().numpy().copy())
        if tick==total:break
        goal=policy.step(t,stop,pos,rot,world_v,omega,q,feet,load,rpy,state_in_path)
        command(plant,q,dq,goal,ref)
        plant.scene.step()
    state=np.array(states);load=np.array(contacts);body=np.array(footprints);q=np.array(joints)
    br=round(stop/DT);idx=np.arange(n)
    rest=(abs(q-ref['joints']).max(2)<=np.deg2rad(3)) & (np.linalg.norm(body[:,:,:,:2]-ref['feet'][:,:2],axis=-1).max(2)<=.01)
    rest &= (load[br:]>1).all(2)&(np.linalg.norm(state[br:,:,2:4],axis=-1)<=.03)
    rest &= (abs(state[br:,:,5]-ref['body'][2])<=.01)&(abs(state[br:,:,6:]-ref['rpy'][:2]).max(2)<=np.deg2rad(1))
    held=np.zeros(n,bool)
    stand_tick=np.full(n,221)
    for j in range(104,121):
        good=rest[j:j+101].all(0)&(np.linalg.norm(state[br+j:br+j+101,:,:2]-state[br+j,:,:2],axis=-1).max(0)<=.01)
        stand_tick=np.where(good&~held,j,stand_tick);held|=good
    speed=state[96:br,:,3].mean(0)
    path=abs(state[:,:,0]).max(0);yaw=np.rad2deg(abs(state[:,:,4]).max(0))

    angles=np.rad2deg(state[::48,:,4]);net=abs(np.diff(angles,axis=0)).max(0)
    airborne=(load[96:br]<1)
    diagonal=((airborne[:,:,0]&airborne[:,:,3])|(airborne[:,:,1]&airborne[:,:,2])).mean(0)
    complete=(len(state)-1)//48
    means=np.rad2deg(state[1:1+complete*48,:,4].reshape(complete,48,n).mean(1))
    hold_yaw=np.rad2deg(abs(state[br+120:,:,4])).max(0)
    diag_cycles=[]
    for a,b,c,d in [(0,3,1,2),(1,2,0,3)]:
        pair=(airborne[:,:,a]&airborne[:,:,b]&~airborne[:,:,c]&~airborne[:,:,d])
        diag_cycles.append(pair.reshape(cycles-2,48,n).any(1))
    upright=state[:,:,5].min(0)>.2
    rows=[dict(direction='left' if sign[i]>0 else 'right',speed_m_s=speed[i]*sign[i],cross_cm=100*path[i],peak_yaw_deg=yaw[i],
               cycle_net_deg=net[i],stop_distance_cm=100*(state[-1,i,1]-state[br,i,1]),stand_1s=held[i],upright=upright[i],
               diagonal_swing_pct=100*diagonal[i],both_diagonals_cycles=(diag_cycles[0]&diag_cycles[1])[:,i].sum(),
               cycle_mean_deg=abs(means[:,i]).max(),boundary_yaw_deg=abs(angles[:,i]).max(),brake_slip_mm=1000*slip[i],min_knee_cm=100*knee[i],nonfoot_n=peak_contact[i]) for i in idx]
    for i,row in enumerate(rows):
        j=br+min(stand_tick[i],120)
        hold_yaw[i]=np.rad2deg(abs(state[j:j+101,i,4])).max()
        stop_cm=100*(state[j,i,1]-state[br,i,1])
        stop_error=stop_cm-48*state[br,i,3]
        row.update(stand_s=stand_tick[i]*DT if held[i] else None,hold_yaw_deg=hold_yaw[i],
                   stand_distance_cm=stop_cm,stand_distance_error_cm=stop_error,
                   passed=bool(upright[i] and held[i] and abs(speed[i]-SPEED)<=.01 and path[i]<=.1
                               and net[i]<=.25 and abs(means[:,i]).max()<=.5 and abs(angles[:,i]).max()<=1.
                               and hold_yaw[i]<=.5 and knee[i]>=.15 and slip[i]<=.01 and peak_contact[i]<=1.
                               and abs(stop_error)<=5 and abs(row['stop_distance_cm']-48*state[br,i,3])<=5
                               and row['both_diagonals_cycles']==cycles-2))
    if residuals is not None:
        diff=np.diff(angles,axis=0)
        distance_error=100*(state[-1,:,1]-state[br,:,1])-.48*100*state[br,:,3]
        residuals.append(np.stack([*(7*(diff-.21)),*(7*(-diff-.21)),*(3*(means-.42)),*(3*(-means-.42)),
                                   *(2*(angles-.85)),*(2*(-angles-.85)),1000*slip-9.55,
                                   3*(15.35-100*knee),path*100-9.5,95*(speed-.356),95*(.344-speed),
                                   distance_error-4.7,-distance_error-4.7,3*(hold_yaw-.44),
                                   3*(np.linalg.norm(body[120:,:,:,:2]-ref['feet'][:,:2],axis=-1).max((0,2))*100-.95),
                                   np.rad2deg(abs(q[120:]-ref['joints']).max((0,2)))-2.85],axis=1))
    if out:
        np.savez_compressed(out/'motion.npz',pos=poses,quat=rotations,links=[l.name for l in plant.robot.links],dt=.02)
        np.savez_compressed(out/'telemetry.npz',state=state,loads=load,stop_tick=br,dt=DT,brake_feet=body,brake_joints=q)
    return rows


def run(args):
    rng=np.random.default_rng(28)
    params=np.tile([.032,.62,.45,.06,.75,.03,.035,.8,110.,.85],(args.candidates,1))
    if len(params)>1:
        params[1:]=rng.uniform([.018,.53,.15,.012,.3,.005,.015,.5,70.,.55],[.053,.76,1.3,.12,2.3,.075,.063,1.,240.,1.12],(len(params)-1,10))
    plant=Plant(len(params),heading_offset=np.deg2rad(args.heading_deg))
    plant.qpos[len(params):]=plant.qpos[:len(params)]
    plant.targets[len(params):]=plant.targets[:len(params)]
    args.out.mkdir(parents=True,exist_ok=True)
    def write(name,rows):
        with (args.out/name).open('w',newline='') as f:
            w=csv.DictWriter(f,rows[0]);w.writeheader();w.writerows(rows)
    def cost(r):
        # Existing path, yaw, knee, slip and Stand limits; leave margin for the reflected rollout.
        upper=[(r['cycle_net_deg'],.19,8.),(r['cycle_mean_deg'],.4,4.),
               (r['boundary_yaw_deg'],.87,2.),(r['brake_slip_mm'],9.4,.75),
               (r['cross_cm'],8.,.8),(abs(r['stop_distance_cm']-16.8),4.5,1.),
               (15.5-r['min_knee_cm'],0.,3.),(abs(abs(r['speed_m_s'])-.35),.006,120.)]
        gaps=np.array([max(0.,value-limit)*scale for value,limit,scale in upper])
        return (1000*(not r['upright'])+40*(not r['stand_1s'])+r['nonfoot_n']+
                max(0,args.fit_cycles-2-r['both_diagonals_cycles'])+gaps.max()+.4*gaps.sum()
                +.02*r['cycle_net_deg']+.006*r['brake_slip_mm'])
    if args.profile:
        chosen=np.load(args.profile)['params']
    elif args.refine:
        chosen=np.load(args.refine)['params']
        if len(chosen)==10:chosen=np.r_[chosen,np.zeros(7)]
        spread=np.array([.004,.027,.13,.014,.2,.01,.006,.10,26.,.09,1.8,1.6,1.6,2.,2.,2.,2.])
        lower=np.array([.015,.50,.05,0,.1,.001,.01,.35,45.,.40,*([-10.]*7)])
        upper=np.array([.065,.80,1.8,.15,3.,.12,.075,1.,320.,1.25,*([10.]*7)])
        elites=np.array([chosen])
        directions=None
        proposals=[]
        if args.linearize:
            from go2_stand_shoot import local_step

        for gen in range(args.rounds):
            count=2*len(params)
            pool=elites[rng.integers(len(elites),size=count)]+rng.normal(size=(count,len(chosen)))*spread
            pool=np.clip(pool,lower,upper)
            pool[:len(elites)]=elites
            errors=[]
            if args.linearize:
                m=len(chosen)
                if count<2*m+14:raise ValueError('Too few lanes for the measured Jacobian')
                unit=np.array([.0007,.004,.015,.002,.025,.001,.0008,.018,3.,.01,*([.18]*7)])
                directions=np.diag(unit*(1.,.5,1.5,.7)[gen%4])
                pool[0]=chosen
                pool[1:1+2*m:2]=chosen+directions
                pool[2:1+2*m:2]=chosen-directions
                for k,v in enumerate(proposals):pool[1+2*m+k]=np.clip(v,lower,upper)
            rows=evaluate(plant,pool,np.ones(count),args.fit_cycles,residuals=errors)
            order=np.argsort([cost(row) for row in rows]);elites=pool[order[:8]]
            if args.linearize:
                e=errors[0]
                rank=e.clip(0).max(1)+.7*np.sort(e.clip(0),axis=1)[:,-6:].mean(1)
                rank+=np.array([30*(not r['stand_1s'])+300*(not r['upright'])+r['nonfoot_n']
                                +max(0,args.fit_cycles-2-r['both_diagonals_cycles']) for r in rows])
                order=np.argsort(rank+.008*np.array([cost(r) for r in rows]))
                elites=pool[order[:8]]
                steps=[local_step(e,1,directions,trust=budget,margin=.03) for budget in (10.,40.)]
                proposals=[chosen+f*step for step in steps for f in (.2,.45,.75,1.,1.4,2.)]
            chosen=elites[0]
            spread=np.maximum(spread*.82,elites.std(0)*.7)
            np.savez(args.out/'pending.npz',params=chosen)
            (args.out/'pending.npz').replace(args.out/'left-profile.npz')
            write('left-fit.csv',[rows[i] for i in order[:8]])
            print(gen,cost(rows[order[0]]),rows[order[0]],flush=True)
    else:
        rows=evaluate(plant,np.tile(params,(2,1)),np.ones(2*len(params)),args.fit_cycles)[:len(params)]
        write('left-fit.csv',rows)
        chosen=params[min(range(len(rows)),key=lambda i:cost(rows[i]))]
    np.savez(args.out/'left-profile.npz',params=chosen)
    # Freeze the left fit before running either direction on the physical Home model.
    n=2*len(params); sign=np.tile([1,-1],len(params))
    rows=evaluate(plant,np.tile(chosen,(n,1)),sign,args.cycles,args.out if n==2 else None,stand_ticks=args.stand_ticks)
    write('comparison.csv',rows[:2])
    print(rows[:2],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    mode=p.add_mutually_exclusive_group()
    mode.add_argument('--fit',action='store_true',help='Fit a new profile using only leftward physics rollouts')
    mode.add_argument('--refine',type=Path)
    mode.add_argument('--profile',type=Path,help='Frozen left profile for paired physical replay')
    p.add_argument('--candidates',type=int)
    p.add_argument('--fit-cycles',type=int,default=8)
    p.add_argument('--cycles',type=int,default=30)
    p.add_argument('--rounds',type=int,default=12)
    p.add_argument('--linearize',action='store_true')
    p.add_argument('--heading-deg',type=float,default=0.)
    p.add_argument('--stand-ticks',type=int,default=150)
    args=p.parse_args()
    if not (args.fit or args.refine or args.profile):
        args.profile=LEFT_PROFILE
    if args.candidates is None:
        args.candidates=1 if args.profile else 64
    if min(args.cycles,args.fit_cycles)<3 or args.stand_ticks<25 or args.candidates<1 or args.rounds<1:
        p.error('Expected at least three cycles, 25 settling ticks and a positive fit population and round count')
    run(args)
