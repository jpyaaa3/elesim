"""Demand a stopping impulse from the measured speed and available stopping distance."""
import argparse
import csv
from pathlib import Path
import numpy as np

import go2_diagonal_impulse as imp
from go2_diagonal_contact_probe import pad_reaction
from go2_diagonal_feedback_ppo import Residual
from go2_diagonal_mirror import replay
from go2_diagonal_paired_receive import choose
from go2_diagonal_receive_ppo import load_policy
from go2_diagonal_terminal_pair import TerminalPair
from go2_diagonal_paired_receive import DirectionalBrake
from go2_stop28_two_landing import TwoLandings
from go2_diagonal_pad_impulse_fit import PadPulse
from go2_diagonal_stop import mirror_joints


class BackwardHandoff(PadPulse):
    """Reuse #28's load-triggered support exchange with a diagonal stopping endpoint."""

    def __init__(self,reference,residual,selected,settings,force_model):
        super().__init__(reference,residual,selected,None,np.zeros((len(settings),8)))
        self.force_model=force_model
        self.settings=settings
        n=len(settings)
        self.groups={}
        self.registered=np.zeros((n,4,3))
        self.stand_feet=.5*(self.ref['feet']+self.ref['feet'][[1,0,3,2]]*[1,-1,1])

    def attach(self,plant,goal,wait,heading):
        super().attach(plant,goal,wait,heading)
        d=(goal[:,0]<0).astype(int)
        self.coeff=self.force_model['best'][d].copy()
        self.condition=(self.force_model['gain'][d],self.force_model['center'],self.force_model['axis'])

    def acquire_support(self,local,t,u,start,phase,pos,inv,feet,load):
        enabled=self.impulse.enabled&(self.settings[:,0]>0)&(self.goal[:,0]<0.)
        entering=np.flatnonzero(start & enabled)
        if len(entering):
            h=self.heading_at_stop[entering]
            vel=self.log['vel'][-1][entering].copy()
            vel[:,1]*=np.sign(self.goal[entering,1])
            world_velocity=inv[entering].inv().apply(vel)[:,:2]
            axis=np.column_stack((np.cos(h),np.sin(h)))
            side=axis[:,::-1]*[-1,1]
            speed=np.column_stack(((world_velocity*axis).sum(1),(world_velocity*side).sum(1)))
            endpoint=self.settings[entering,1,None]*speed
            self.groups[int(entering[0])]=(entering,TwoLandings(len(entering)),endpoint)
        for ids,landing,endpoint in self.groups.values():
            # #28 samples load transfer every 20 ms and holds the target between samples.
            tick=int(round(u[ids[0]]*100))
            if tick<0 or tick>56:
                continue
            if tick%2==0:
                rot=inv[ids].inv()
                vel=self.log['vel'][-1][ids].copy()
                vel[:,1]*=np.sign(self.goal[ids,1])
                quat=rot.as_quat()[:,[3,0,1,2]]
                progress=np.clip(u[ids]/.27,0.,1.)
                travel=-endpoint[:,0]*(1.-(1.-progress)**2)
                self.registered[ids]=landing.update(np.full(len(ids),tick//2),self.heading_at_stop[ids],
                    pos[ids],-endpoint[:,0]/.48,travel,feet[ids],load[ids],self.stand_feet,
                    rot.apply(vel)[:,:2],quat,stop_xy=endpoint)
            gain=self.settings[ids,0]*np.clip((.55-u[ids])/.13,0.,1.)
            local[ids]+=gain[:,None,None]*(self.registered[ids]-local[ids])
        return local


class PhaseHandoff(PadPulse):
    """Decelerate using CTS until the arriving diagonal can receive the terminal brake."""

    def __init__(self,ref,residual,selected,settings,force_model):
        super().__init__(ref,residual,selected,None,np.zeros((len(settings),8)))
        self.settings=settings
        self.model_for_entry=force_model
        self.last_command=np.zeros((len(settings),3))
        self.deadline=np.zeros(len(settings))
        self.latched=np.ones(len(settings),bool)
        self.shift=np.zeros(len(settings))
        self.arriving=np.zeros((len(settings),4),bool)

    def attach(self,plant,goal,wait,heading):
        super().attach(plant,goal,wait,heading)
        d=(goal[:,0]<0).astype(int);m=self.model_for_entry
        self.coeff=m['best'][d].copy()
        self.condition=(m['gain'][d],m['center'],m['axis'])

    def cts_brake_command(self,command,age,vel,omega,heading_error,plant):
        from go2_cts_batch import foot_sample
        moving=age<0
        self.last_command[moving]=command[moving]
        entry=np.flatnonzero((age==0)&(self.goal[:,0]<0)&(self.settings[:,0]>0))
        if len(entry):
            q,dq=plant.joints()
            _,load=foot_sample(plant.robot,plant.scene.entities[0],plant.feet)
            right=self.goal[entry,1]<0
            q=np.where(right[:,None],mirror_joints(q[entry]),q[entry])
            dq=np.where(right[:,None],mirror_joints(dq[entry]),dq[entry])
            physical=load[entry]
            canonical=np.where(right[:,None],physical[:,[1,0,3,2]],physical)
            points=np.column_stack((q,.022*dq,.05*np.clip(canonical/120.,0.,1.)))
            bank=self.impulse.bank[0][:,1]
            gap=np.linalg.norm(points[:,None]-bank,axis=2)
            ix=gap.argmin(1)
            unknown=gap[np.arange(len(ix)),ix]>self.impulse.support_radius[ix,1]
            ids=entry[unknown]
            physical=physical[unknown]
            a=np.array([True,False,False,True])
            first=physical[:,a].sum(1)<physical[:,~a].sum(1)
            self.arriving[ids]=first[:,None]==a
            self.latched[ids]=False
            self.deadline[ids]=self.settings[ids,0]
        ids=np.flatnonzero(~self.latched & (age>=0))
        if len(ids):
            command[ids]=self.last_command[ids]*np.clip(1.-age[ids]*.02/.10,0.,1.)[:,None]

    def finish(self,plant,t,q,dq,pos,inv,feet,load,vel,heading,demand):
        pending=~self.latched&(t>=0)
        support=np.all(~self.arriving|(load>=self.settings[:,1,None]),axis=1)
        register=pending&((t>=self.deadline)|((t>=.01)&support))
        self.shift[register]=t[register]
        self.latched[register]=True
        # The parent logs from the original request, including every contact,
        # every millimetre and every yaw window during this acquisition phase.
        elapsed=np.where(self.shift==0.,t,np.rint((t-self.shift)*100)*.01)
        elapsed=np.where(self.latched,elapsed,-.01)
        super().finish(plant,elapsed,q,dq,pos,inv,feet,load,vel,heading,demand)


class MovingCapture(DirectionalBrake):
    """Begin the body trajectory at the measured walking velocity above the planted feet."""

    def __init__(self, reference, residual, selected, settings):
        super().__init__(reference, residual, selected)
        self.settings = settings
        self.entry_velocity = np.zeros((len(settings), 2))

    def capture_delay(self):
        # Preserve the original capture for an entry covered by the demonstrated table.
        return np.where(self.impulse.enabled & (self.settings[:, 2] > 0), self.settings[:, 0], .06)

    def capture_body_path(self, original, age, start, velocity):
        self.entry_velocity[start] = velocity[start, :2]
        duration = self.settings[:, 1]
        progress = np.clip(age / duration, 0., 1.)
        blend = progress**2 * (3. - 2.*progress)
        travel = self.endpoint[:, :2] - self.origin[:, :2]
        # Cubic Hermite interpolation preserves the measured entry derivative
        # and ends at the existing capture point with zero horizontal velocity.
        tangent = (duration * progress * (1. - progress)**2)[:, None]
        xy = self.origin[:, :2] + travel * blend[:, None] + tangent * self.entry_velocity
        enabled = self.impulse.enabled & (self.settings[:, 2] > 0)
        original[enabled, :2] = xy[enabled]
        return original


class MeasuredSwing(DirectionalBrake):
    """Lift a pad vertically first and move it horizontally after measured liftoff."""

    def __init__(self,reference,residual,selected,settings):
        super().__init__(reference,residual,selected)
        self.settings=settings
        self.airborne=np.zeros((len(settings),4),bool)
        self.finished=self.airborne.copy()
        self.swing_start=np.zeros((len(settings),4))
        self.ground_xy=np.zeros((len(settings),4,2))
        self.aim=self.ground_xy.copy()

    def correct_final_placement(self,world,end,phase,u,feet,load):
        strength,threshold,_=self.settings.T
        active=self.impulse.enabled&(strength>0)&(u>=0)
        entering=np.isclose(u,0)&active
        self.ground_xy[entering]=feet[entering,:,:2]
        leave=active[:,None]&~self.airborne&(phase>0)&(load<threshold[:,None])
        self.airborne|=leave
        self.swing_start[leave]=phase[leave]
        self.ground_xy[leave]=feet[leave,:2]
        alpha=np.clip((phase-self.swing_start)/np.maximum(.05,1.-self.swing_start),0.,1.)
        alpha=alpha*alpha*(3.-2.*alpha)
        land=active[:,None]&self.airborne&~self.finished&(phase>.45)&(load>12.)
        self.ground_xy[land]=feet[land,:2]
        self.finished|=land
        swing=self.airborne&~self.finished
        self.aim=self.ground_xy+(end[:,:,:2]-self.ground_xy)*(swing*alpha)[:,:,None]
        weight=(active*strength)[:,None,None]
        world[:,:,:2]+=weight*(self.aim-world[:,:,:2])
        return world

    def acquire_support(self,local,t,u,start,phase,pos,inv,feet,load):
        strength,_,tracking=self.settings.T
        registered=~self.airborne|self.finished
        aim=feet.copy()
        aim[:,:,:2]=self.aim
        measured=np.einsum('nij,nfj->nfi',inv.as_matrix(),aim-pos[:,None])
        weight=(strength*tracking*self.impulse.enabled*np.clip((.47-u)/.10,0.,1.))[:,None]
        local[:,:,:2]+=(measured[:,:,:2]-local[:,:,:2])*(
            weight*registered*np.clip(load/25.,0.,1.))[:,:,None]
        return local


class FrictionProjection(DirectionalBrake):
    """Keep the estimated next reaction inside each loaded paw's friction pyramid."""

    def __init__(self, reference, residual, selected, settings):
        super().__init__(reference, residual, selected)
        self.settings=settings
        self.previous=np.zeros((len(settings),12))
        self.previous_load=np.zeros((len(settings),4))

    def filter_motor_effort(self,plant,t,lanes,tau,q,dq):
        nominal=super().filter_motor_effort(plant,t,lanes,tau,q,dq)
        ids=lanes[self.impulse.enabled[lanes]&(self.settings[lanes,1]>0)&(t[lanes]<.39)]
        if not len(ids):
            return nominal
        mu,authority,preview=self.settings[ids].T
        reaction=pad_reaction(plant)[ids]
        load=reaction[:,:,2]
        contact=load>2.
        dofs=np.r_[np.arange(6),plant.legs]
        mass=plant.robot.get_mass_mat(envs_idx=ids).cpu().numpy()[:,dofs][:,:,dofs]
        jac=np.stack([plant.robot.get_jacobian(foot,[-.002,0.,0.])[ids,:3].cpu().numpy()
                      for foot in plant.feet],axis=1)[:,:,:,dofs]
        constraints=(jac*contact[:,:,None,None]).reshape(len(ids),12,18)
        selection=np.broadcast_to(np.eye(18)[:,6:],(len(ids),18,12))
        response=np.linalg.solve(mass,np.concatenate((selection,constraints.transpose(0,2,1)),axis=2))
        slope=-np.linalg.solve(constraints@response[:,:,12:]+.001*np.eye(12),constraints@response[:,:,:12])
        slope=slope.reshape(len(ids),4,3,12)
        low=np.clip(23.5*(-1-dq[ids]/30),-23.5,0)
        high=np.clip(23.5*(1-dq[ids]/30),0,23.5)
        feed=np.clip(nominal[ids],low,high)
        last=feed-self.previous[ids]
        persistent=(self.previous_load[ids]>2.)&contact&(t[ids,None]>0.)
        forecast=reaction+preview[:,None,None]*persistent[:,:,None]*np.einsum('nfij,nj->nfi',slope,last)
        # Penalize changes to net braking force and yaw. Use all four
        # signed tangential faces so a correction cannot just switch faces.
        lever=self.log['feet'][-1][ids,:,:2]-self.log['pos'][-1][ids,None,:2]
        moment=(lever[:,:,0,None]*slope[:,:,1]-lever[:,:,1,None]*slope[:,:,0]).sum(1)
        preserve=np.concatenate((slope.sum(1),3.*moment[:,None]),axis=1)
        metric=np.eye(12)+.04*preserve.transpose(0,2,1)@preserve
        signs=np.array([[-1.,-1.],[-1.,1.],[1.,-1.],[1.,1.]])
        faces=np.einsum('ai,nfij->nfaj',signs,slope[:,:,:2])-mu[:,None,None,None]*slope[:,:,2,None,:]
        excess=forecast[:,:,:2]@signs.T-mu[:,None,None]*forecast[:,:,2,None]
        faces=faces.reshape(len(ids),16,12);excess=excess.reshape(len(ids),16)
        enabled=np.repeat(contact,4,axis=1)
        direction=np.linalg.solve(metric,faces.transpose(0,2,1)).transpose(0,2,1)
        norm=(direction*faces).sum(2)+.05
        row=np.arange(len(ids));change=np.zeros_like(feed)
        cap=authority*np.clip((.39-t[ids])/.06,0.,1.)
        lower=np.maximum(low-feed,-cap[:,None]);upper=np.minimum(high-feed,cap[:,None])
        for _ in range(12):
            violation=np.where(enabled,excess+np.einsum('nkj,nj->nk',faces,change),0.)
            worst=np.argmax(violation,axis=1)
            step=np.maximum(0.,violation[row,worst])/norm[row,worst]
            change=np.clip(change-step[:,None]*direction[row,worst],lower,upper)
        nominal[ids]=feed+change
        self.previous[ids]=nominal[ids]
        self.previous_load[ids]=load
        return nominal


def reactions(measured,lever,normal,demand,friction):
    load=normal/np.maximum(1.,normal.sum(1,keepdims=True))
    # Match the requested total force. Keep the measured vertical-axis moment
    # about the assembly COM so the existing yaw controller remains effective.
    n=len(normal);a=np.zeros((n,3,4,2))
    a[:,0,:,0]=1.;a[:,1,:,1]=1.
    a[:,2,:,0]=-lever[:,:,1];a[:,2,:,1]=lever[:,:,0]
    a=a.reshape(n,3,8)
    moment=(a[:,2]*measured.reshape(n,8)).sum(1)
    target=np.column_stack((demand,moment))
    distributed=a*np.repeat(load,2,axis=1)[:,None]
    inverse=distributed.transpose(0,2,1)@np.linalg.inv(distributed@a.transpose(0,2,1)+np.diag([.012,.012,.001]))
    out=measured.copy();limit=friction[:,None]*normal
    for _ in range(5):
        error=target-(a@out.reshape(n,8,1))[:,:,0]
        out+=(inverse@error[:,:,None]).reshape(n,4,2)
        out*=np.minimum(1.,limit/np.maximum(.01,abs(out).sum(2)))[:,:,None]
    return out


class DistanceBrake(TerminalPair):
    def __init__(self,reference,res,selected,terminal,settings):
        super().__init__(reference,res,selected,np.zeros(len(settings)),terminal)
        self.settings=settings
        self.start_com=np.zeros((len(settings),2));self.axis=np.zeros_like(self.start_com)

    def filter_motor_effort(self,plant,t,lanes,tau,q,dq):
        import genesis as gs
        result=super().filter_motor_effort(plant,t,lanes,tau,q,dq)
        ids=lanes[self.impulse.enabled[lanes]&(self.settings[lanes,1]>0)&(t[lanes]<.20)]
        if not len(ids):return result
        dist,gain,friction=self.settings[ids].T
        center=plant.robot.get_links_pos([0],envs_idx=ids,ref=gs.link_ref_frame.root_COM).cpu().numpy()[:,0,:2]
        # Mass-weighted link COM velocity includes payload and limb motion.
        mass=plant.robot.get_links_mass().cpu().numpy()
        if mass.ndim==1:mass=np.broadcast_to(mass,(len(ids),len(mass)))
        else:mass=mass[ids]
        speeds=plant.robot.get_links_vel(envs_idx=ids,ref=gs.link_ref_frame.link_COM).cpu().numpy()[:,:,:2]
        velocity=(speeds*mass[:,:,None]).sum(1)/mass.sum(1)[:,None]
        entry=t[ids]==0.
        self.start_com[ids[entry]]=center[entry]
        self.axis[ids[entry]]=velocity[entry]/np.maximum(.01,np.linalg.norm(velocity[entry],axis=1,keepdims=True))
        room=np.maximum(.025,dist-((center-self.start_com[ids])*self.axis[ids]).sum(1))
        speed=np.linalg.norm(velocity,axis=1)
        decel=np.minimum(7.,speed**2/(2.*room))
        demand=-mass.sum(1)[:,None]*velocity*(decel/np.maximum(.01,speed))[:,None]
        observed=pad_reaction(plant)[ids]
        lever=self.log['feet'][-1][ids,:,:2]-center[:,None]
        desired=reactions(observed[:,:,:2],lever,observed[:,:,2],demand,friction)
        # Whole-body braking force comes through measured support. Changes go
        # through leg torques only and retain the controller's motor envelope.
        jac=np.stack([plant.robot.get_jacobian(foot,[-.002,0.,0.])[ids,:2].cpu().numpy()
                      for foot in plant.feet],axis=1)[:,:,:,plant.legs]
        delta=-np.einsum('nfij,nfi->nj',jac,desired-observed[:,:,:2])
        factor=gain*np.minimum(1.,10./np.maximum(.01,abs(delta).max(1)))
        result[ids]+=delta*(factor*np.clip((.20-t[ids])/.04,0.,1.))[:,None]
        return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('actor','reference','primary','policy','root','out'):p.add_argument(k,type=Path)
    p.add_argument('--settings',type=Path)
    mode=p.add_mutually_exclusive_group()
    mode.add_argument('--moving-capture',action='store_true')
    mode.add_argument('--project-friction',action='store_true')
    mode.add_argument('--measured-swing',action='store_true')
    mode.add_argument('--backward-handoff',action='store_true')
    mode.add_argument('--phase-handoff',action='store_true')
    p.add_argument('--encoder')
    p.add_argument('--video-start',type=int,choices=range(8),default=4)
    a=p.parse_args();imp.KNOTS=imp.FINE_KNOTS
    with np.load(a.primary) as z:primary=dict(z)
    with np.load(a.root/'terminal/model.npz') as z:terminal=dict(z)
    if a.backward_handoff or a.phase_handoff:
        with np.load(a.root/'adaptive/forces.npz') as z:force_model=dict(z)
    selected=choose(a.root);policy=load_policy(a.policy)
    def study(settings):
        if a.phase_handoff:
            return PhaseHandoff(a.reference,Residual(len(settings),primary,policy,0,0.,impact=True),selected,settings,force_model)
        if a.backward_handoff:
            return BackwardHandoff(a.reference,Residual(len(settings),primary,policy,0,0.,impact=True),selected,settings,force_model)
        if a.measured_swing:
            return MeasuredSwing(a.reference,Residual(len(settings),primary,policy,0,0.,impact=True),selected,settings)
        if a.project_friction:
            return FrictionProjection(a.reference,Residual(len(settings),primary,policy,0,0.,impact=True),selected,settings)
        if a.moving_capture:
            return MovingCapture(a.reference,Residual(len(settings),primary,policy,0,0.,impact=True),selected,settings)
        return DistanceBrake(a.reference,Residual(len(settings),primary,policy,0,0.,impact=True),selected,terminal,settings)
    if a.settings:
        with np.load(a.settings) as z:cfg=np.tile(np.repeat(z['settings'],2,axis=0),(8,1))
        replay(a.actor,a.out,imp.STARTS,a.encoder,study(cfg),a.video_start)
        return
    profiles=np.array([(.10,0.,.6),*[(d,g,mu) for d in (.075,.105) for g in (.4,1.) for mu in (.52,.72)]])
    if a.moving_capture:
        profiles=np.array([(.06,.20,0.),*[(delay,duration,1.) for delay in (.0,.02,.04,.06)
                                          for duration in (.12,.22,.32)]])
    if a.project_friction:
        profiles=np.array([(.65,0.,0.),*[(mu,cap,preview) for mu in (.48,.66)
                                        for cap in (4.,11.) for preview in (0.,.65)]])
    if a.measured_swing:
        profiles=np.array([(0.,1.,0.),*[(strength,threshold,tracking) for strength in (.45,.95)
                                        for threshold in (1.,8.) for tracking in (0.,.8)]])
    if a.backward_handoff:
        profiles=np.array([(0.,.09,0.),(.5,.09,0.),(1.,.09,0.)])
    if a.phase_handoff:
        profiles=np.array([(0.,0.,0.),(.02,20.,0.),(.04,20.,0.),(.05,40.,0.)])
    pop=len(profiles);cfg=np.tile(np.repeat(profiles,2,axis=0),(8,1))
    rng=np.random.default_rng(2721);starts=[(w+int(rng.choice([-1,1])),h+rng.uniform(-.012,.012)) for w,h in imp.STARTS]
    plant=imp.Plant(8*pop);actor=imp.DiagonalPolicy(a.actor);measure=[]
    for mirror in (False,True):
        root=a.out/('reflected' if mirror else 'original')
        replay(a.actor,root,[s for s in starts for _ in profiles],brake_study=study(cfg),left_only=True,
               reflect_left_warmup=mirror,plant=plant,policy=actor)
        with (root/'braking.csv').open() as f:
            m=np.array([[float(r[k]) for k in ('slip_mm','max_cycle_net_deg','final_distance_cm','peak_distance_cm','stand_ok')] for r in csv.DictReader(f)])
        measure.extend(m.reshape(8,pop,2,5))
    m=np.array(measure)
    with np.load(a.root/'references/references.npz') as z:bound=z['metrics'][:,:2,:,2:4].min(1)
    eligible=(m[...,2:4]<=bound[:,None]).all(3)&(m[...,4]>0)
    severity=np.maximum(m[...,0]/10.,m[...,1]/.25)
    chosen=[]
    for d in (0,1):
        chosen.append(max(range(pop),key=lambda j:((eligible[:,j,d]&(severity[:,j,d]<=1.)).sum(),
            -(severity[:,j,d]+2.*~eligible[:,j,d]).mean())))
    np.savez_compressed(a.out/'settings.npz',settings=profiles[chosen],profiles=profiles,metrics=m)
    print('left distance-force choices',chosen,flush=True)


if __name__=='__main__':
    main()
