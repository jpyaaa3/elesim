"""Frozen Home gait equations, with the reference joint-major motor layout."""
import numpy as np

from ..locomotion.kinematics import GO2_STAND_Q

DT = .01
PERIOD = .48
SPEED = .35
LEG_ORDER = np.arange(12).reshape(3, 4).T.ravel()
JOINT_ORDER = np.argsort(LEG_ORDER)
STAND_Q = np.array(list(GO2_STAND_Q.values()))[JOINT_ORDER]
LEFT = np.array([1, -1, 1, -1])
FRONT = np.array([1, 1, -1, -1])


def mirror(q):
    return (q.reshape(*q.shape[:-1], 4, 3)[..., [1, 0, 3, 2], :] * [-1, 1, 1]).reshape(q.shape)


def leg_angles(feet):
    x=feet[...,0]-.1934*FRONT
    y=feet[...,1]-.0465*LEFT
    z=feet[...,2]
    depth=np.sqrt(np.maximum(y*y+z*z-.0955**2,1.e-6))
    hip=np.arctan2(y,-z)-np.arctan2(.0955*LEFT,depth)
    flex=np.arccos(np.clip(np.hypot(x,depth)/.426,0,1))
    return np.stack((hip,np.arctan2(-x,depth)+flex,-2*flex),axis=-1)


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
    return STAND_Q[LEG_ORDER]+(leg_angles(foot)-leg_angles(ref['feet'])).reshape(-1,12)


def motor_goal(t,stop,ref,params,sign,position,velocity,yaw,yaw_rate):
    """Reflect measured polar/axial components into the left controller's frame."""
    xy=position.copy()
    v=velocity.copy()
    xy[:,1]=sign*xy[:,1]-distance(t,stop)
    vref=(distance(t+.0001,stop)-distance(t-.0001,stop))/.0002
    v[:,1]=sign*v[:,1]-vref
    goal=left_goal(t,stop,ref,(xy,v,yaw*sign,yaw_rate*sign),params)
    goal[sign<0]=mirror(goal[sign<0])
    return goal[:,JOINT_ORDER]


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
    hip,thigh,calf=q[:,LEG_ORDER].reshape(n,4,3).transpose(2,0,1)
    fx,fy,fz=force.transpose(2,0,1)
    depth=.213*(np.cos(thigh)+np.cos(thigh+calf))
    reach=-.213*(np.sin(thigh)+np.sin(thigh+calf))
    lateral=.0955*np.array([1,-1,1,-1])
    tau=np.stack(((depth*np.cos(hip)-lateral*np.sin(hip))*fy+(lateral*np.cos(hip)+depth*np.sin(hip))*fz,
                  -depth*fx+reach*(np.sin(hip)*fy-np.cos(hip)*fz),
                  -.213*np.cos(thigh+calf)*fx-.213*np.sin(thigh+calf)*(np.sin(hip)*fy-np.cos(hip)*fz)),axis=-1)
    return tau.reshape(n,12)[:,JOINT_ORDER]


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
        preload=.5*(preload+mirror(preload[LEG_ORDER])[JOINT_ORDER])
        goal+=envelope*(preload+(effort+ref['kd']*params[:,9,None]*self.filtered_rate)/ref['kp'])
        if t>=stop+1.03-1.e-8:
            goal[:]=STAND_Q
        return goal


def ease(u):
    u=np.clip(u,0,1)
    return u*u*(3-2*u)


def reflect_joints(q,right):
    out=q.copy()
    out[right]=mirror(out[right])
    return out


def diagonal_balance(load,sign):
    total=np.maximum(load.sum(1),1.)
    return sign*(load[:,0]+load[:,3]-load[:,1]-load[:,2])/total


def phase_parameters(table,phase,load,sign):
    # Circular interpolation favors samples with similar actual diagonal load.
    delta=np.abs((phase[:,None]-table['phase']+.5)%1-.5)
    balance=diagonal_balance(load,sign)
    distance=delta**2+(.012*(balance[:,None]-table['balance']))**2
    indices=np.argsort(distance,axis=1)[:,:2]
    d=np.take_along_axis(distance,indices,axis=1)
    weight=1/np.maximum(d,1e-10)
    return (table['params'][indices]*weight[:,:,None]).sum(1)/weight.sum(1)[:,None]


class PivotSteps:
    def __init__(self,ref,params,sign,origin,heading,rot,feet,load,speed=.15,brake=None):
        self.ref,self.params,self.sign,self.origin,self.heading=ref,params,sign,origin,heading
        self.brake=brake
        self.brake_origin=None
        self.phase_brake=None
        self.phase_table=None
        self.speed=speed
        self.weight=load.sum(1)
        self.offset=rot.apply((feet*load[:,:,None]).sum(1)/self.weight[:,None]-origin)
        self.offset[:,2]=0
        self.previous=np.tile(STAND_Q,(len(sign),1))
        self.rate=np.zeros_like(self.previous)
        self.integral=np.zeros(len(sign))

    def step(self,t,stop,pos,rot,vel,omega,q,feet,load,cts):
        ref,sign=self.ref,self.sign
        period,lift,duty,advance,angle_gain,share,trim=self.params.T
        if t>=stop+1.03-1e-8:return np.tile(STAND_Q,(len(sign),1))
        def heading(s):
            return self.speed*(ramp_distance(s,.24)-ramp_distance(s-stop,.24))
        rate=self.speed*(ease(t/.24)-ease((t-stop)/.24))
        p=period[:,None]
        phase=np.array([0,.5,.5,0])
        start=(np.floor(t/p-phase+1e-9)+phase)*p
        swing=p*(1-duty[:,None])
        mid=start+(p+swing)/2
        target=np.where(start>=0,heading(mid),0)
        prior=np.where(start>=p-1e-8,heading(mid-p),0)
        u=np.clip((t-start)/swing,0,1)
        fade=ease(t/.12)*ease((stop+.90-t)/.30)
        rpy=rot.inv().as_euler('xyz')
        yaw_error=sign*(rpy[:,2]-self.heading)-heading(t)
        yaw_error=np.arctan2(np.sin(yaw_error),np.cos(yaw_error))
        self.integral=np.clip(self.integral+DT*yaw_error,-.2,.2)
        angle=advance[:,None]*(prior+(target-prior)*ease(u)-heading(t))+fade*(angle_gain*yaw_error)[:,None]
        foot=np.broadcast_to(ref['feet'],feet.shape).copy()
        x,y=ref['feet'][:,:2].T
        foot[:,:,0]=np.cos(angle)*x-np.sin(angle)*y
        foot[:,:,1]=np.sin(angle)*x+np.cos(angle)*y
        elevation=.017*fade
        foot[:,:,2]+=lift[:,None]*np.sin(np.pi*u)**2*np.clip((target-prior)/.015,0,1)-elevation
        delta=pos-self.origin
        braking=self.brake is not None and t>=stop
        if braking:
            if self.brake_origin is None:
                self.brake_origin=pos.copy()
                if self.phase_table is not None:
                    self.phase_brake=phase_parameters(self.phase_table,t/period,load,sign)
                if self.phase_brake is not None:
                    pair_load=diagonal_balance(load,sign)
                    self.pair_bias=pair_load[:,None]*np.array([1,-1,-1,1])
            delta=pos-self.brake_origin
            # Move the last two footprints while those feet are in swing.
            # Unload the placement offset smoothly during the native Stand handoff.
            age=t-stop
            swing_count=ease((start-stop+p)/p+(u-1))
            trim_xy=self.brake[:,:2]
            if self.brake.shape[1]>4:
                trim_xy=trim_xy+ease((age-.18)/.22)*self.brake[:,5:7]
            if self.phase_brake is not None:
                early_x,early_y,late_x,late_y,support_gain,relift,kp,kd=self.phase_brake.T
                # Modulate each diagonal's landing by its share of load at the request.
                shift=np.stack((early_x,early_y),axis=1)[:,None,:]*(1-support_gain[:,None]*self.pair_bias)[:,:,None]
                blend=ease(age/.16)
                shift=shift*(1-blend)+blend*np.stack((late_x,late_y),axis=1)[:,None,:]
                foot[:,:,:2]+=fade*ease(age/.065)*shift
                # One more replant during load transfer lets the feet take up
                # the terminal placement before the native gains take over.
                foot[:,:,2]+=relift[:,None]*np.sin(np.pi*u)**2*ease(age/.12)*ease((.55-age)/.18)
            foot[:,:,:2]+=trim_xy[:,None]*swing_count[:,:,None]*ease(age/.13)*fade
        corr=rot.apply(delta)[:,:2]+.14*vel[:,:2]
        corr[:,1]*=sign
        foot[:,:,:2]+=fade*np.clip(.65*corr,-.04,.04)[:,None]
        joint=STAND_Q[LEG_ORDER]+(leg_angles(foot)-leg_angles(ref['feet'])).reshape(-1,12)
        goal=reflect_joints(joint,sign<0)[:,JOINT_ORDER]+fade*trim[:,None]*np.clip(cts-STAND_Q,-.35,.35)
        scheduled=1-np.clip(6*np.sin(np.pi*u),0,1)
        scheduled[sign<0]=scheduled[sign<0][:,[1,0,3,2]]
        weights=(1-share[:,None])*scheduled+share[:,None]*np.clip(load/23,0,1)
        world_v=rot.inv().apply(vel)
        if braking and self.brake.shape[1]>4:
            # Compensate the yaw moment from the offset landings during braking.
            yaw_error=yaw_error-self.brake[:,4]*ease((t-stop)/.15)
        acc=-23*delta-6*world_v
        if braking:
            acc[:,:2]-=self.brake[:,2,None]*delta[:,:2]+self.brake[:,3,None]*world_v[:,:2]
        if braking and self.phase_brake is not None:
            acc[:,:2]-=kp[:,None]*delta[:,:2]+kd[:,None]*world_v[:,:2]
        acc[:,2]=9.81+95*(ref['body'][2]+elevation-pos[:,2])-10*world_v[:,2]
        moment=np.column_stack((-65*(rpy[:,0]-sign*ref['rpy'][0])-6*omega[:,0],
                                -75*(rpy[:,1]-ref['rpy'][1])-7*omega[:,1],
                                -sign*(95*yaw_error+85*self.integral)-9*(omega[:,2]-sign*rate)))
        effort=support_effort(q,feet,pos,rot,self.weight,weights,self.offset,acc,rot.inv().apply(moment))
        self.rate+=.45*(np.clip((goal-self.previous)/DT,-8,8)-self.rate)
        self.previous=goal.copy()
        preload=ref['joints']-STAND_Q
        preload=.5*(preload+reflect_joints(preload[None,LEG_ORDER],np.array([True]))[0,JOINT_ORDER])
        return goal+ease(t/.09)*ease((stop+1.03-t)/.20)*(preload+(effort+ref['kd']*self.rate)/ref['kp'])
