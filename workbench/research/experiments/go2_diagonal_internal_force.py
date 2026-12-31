"""Reallocate contact forces during the first catch without adding planar force or yaw moment."""
import argparse
import csv
from pathlib import Path

import numpy as np
import torch

import go2_diagonal_impulse as imp
from go2_cts_batch import foot_sample
from go2_diagonal_feedback_ppo import Policy, Residual, Rollout
from go2_diagonal_mirror import replay
from go2_diagonal_stop import mirror_joints


def redistribute(xy, load, speed, drift, settings):
    # Forces below act on the toes. Drive against predicted pad motion and
    # temporarily shift vertical load toward the pads at greatest risk.
    gain, pressure, cap = settings.T
    bearing = np.clip((load - 1.) / 20., 0., 1.)
    risk = speed + 22. * drift
    correction = np.zeros((*load.shape, 3))
    correction[:, :, :2] = -gain[:, None, None] * risk
    correction[:, :, 2] = -pressure[:, None] * np.clip(np.linalg.norm(risk, axis=2), 0., 1.)
    correction *= bearing[:, :, None]
    center = (xy * bearing[:, :, None]).sum(1) / np.maximum(bearing.sum(1)[:, None], 1.e-8)
    lever = xy - center[:, None]
    n = len(xy)
    matrix = np.zeros((n, 4, 4, 3))
    matrix[:, 0, :, 0] = matrix[:, 1, :, 1] = matrix[:, 2, :, 2] = 1.
    matrix[:, 3, :, 0] = -lever[:, :, 1]
    matrix[:, 3, :, 1] = lever[:, :, 0]
    matrix = matrix.reshape(n, 4, 12)
    weighted = matrix * np.repeat(bearing, 3, axis=1)[:, None]
    u = correction.reshape(n, 12, 1)
    u -= weighted.transpose(0,2,1) @ (np.linalg.pinv(weighted @ matrix.transpose(0,2,1), hermitian=True) @ (matrix @ u))
    force = u.reshape(n, 4, 3)
    scale = cap / np.maximum(np.linalg.norm(force, axis=2).max(1), 1.e-8)
    return force * np.minimum(1., scale)[:, None, None]


class Study(Rollout):
    def __init__(self, reference, impulse, settings):
        super().__init__(reference, True, load_brake=True, impulse=impulse)
        self.settings = settings
        self.anchor = np.zeros((len(settings), 4, 2))
        self.contact = np.zeros((len(settings), 4), bool)

    def pad_command(self,plant,ids,xy,load,speed,drift):
        return redistribute(xy,load,speed,drift,self.settings[ids])

    def filter_motor_effort(self, plant, t, lanes, tau, q, dq):
        ids = lanes[self.impulse.enabled[lanes] & (self.settings[lanes, 2] > 0) & (t[lanes] < .22)]
        if not len(ids):
            return tau
        load = self.log['load'][-1][ids]
        xy = self.log['feet'][-1][ids, :, :2]
        contact = load > 1.
        renew = (~self.contact[ids]) | (~contact)
        self.anchor[ids] = np.where(renew[:, :, None], xy, self.anchor[ids])
        self.contact[ids] = contact
        jac = np.stack([plant.robot.get_jacobian(foot, [-.002,0.,0.])[ids,:3].cpu().numpy()
                        for foot in plant.feet], axis=1)
        rates = plant.robot.get_dofs_velocity(envs_idx=ids).cpu().numpy()
        speed = (jac[:,:,:2] @ rates[:,None,:,None])[...,0]
        force = self.pad_command(plant,ids,xy,load,speed,xy-self.anchor[ids])
        delta = np.einsum('nfij,nfi->nj',jac[:,:,:,plant.legs],force)
        # Uniform saturation preserves the relative allocations.
        factor = np.minimum(1., 9. / np.maximum(np.abs(delta).max(1), 1.e-8))
        result = tau.copy()
        result[ids] += delta * factor[:,None]
        return result


class PayloadWrench(Rollout):
    """Place the wrench origin at the loaded assembly's measured center of mass."""

    def __init__(self,reference,impulse,settings):
        super().__init__(reference,True,load_brake=True,impulse=impulse)
        self.settings=settings

    def attach(self,plant,goal,wait,heading):
        super().attach(plant,goal,wait,heading)
        measured=plant.robot.get_links_mass().cpu().numpy().sum(axis=-1)
        self.weight=np.broadcast_to(measured*9.81,(len(goal),)).copy()
        self.com_record=np.zeros((len(goal),3))

    def payload_wrench_reference(self,plant,t,pos,inv,reflection):
        import genesis as gs
        center=plant.robot.get_links_pos([0],ref=gs.link_ref_frame.root_COM).cpu().numpy()[:,0]*reflection
        entry=t==0.
        self.com_record[entry]=inv.apply(center-pos)[entry]
        horizontal,vertical,use_mass=self.settings.T
        active=self.impulse.enabled&(t>=0.)
        fraction=np.column_stack((horizontal,horizontal,vertical))*active[:,None]
        return pos+fraction*(center-pos),192.+active*use_mass*(self.weight-192.)

    def save(self,out):
        super().save(out)
        np.savez_compressed(out/'payload.npz',canonical_offset_body_m=self.com_record,weight_n=self.weight)


class FrictionMargin(Study):
    def pad_command(self,plant,ids,xy,load,speed,drift):
        from go2_diagonal_contact_probe import pad_reaction
        reaction=pad_reaction(plant)[ids]
        margin,gain,cap=self.settings[ids].T
        n=len(ids)
        lever=xy-self.log['pos'][-1][ids,None,:2]
        support=np.clip((load-1.)/12.,0.,1.)
        # A positive toe-motor force reduces the reaction on that toe.
        # Keep yaw moment and total vertical load unchanged while moving
        # shear away from the face of the measured friction pyramid.
        a=np.zeros((n,4,4,3))
        a[:,0,:,0]=1.
        a[:,1,:,1]=1.
        a[:,2,:,2]=1.
        a[:,3,:,0]=-lever[:,:,1]
        a[:,3,:,1]=lever[:,:,0]
        a=a.reshape(n,4,12)
        weights=np.repeat(support,3,axis=1)
        weighted=a*weights[:,None]
        reg=np.diag([.12,.12,1.e-8,1.e-8])
        inverse=weighted.transpose(0,2,1)@np.linalg.inv(weighted@a.transpose(0,2,1)+reg)
        def distribute(force):
            u=force.reshape(n,12,1)
            return (u-inverse@(a@u)).reshape(n,4,3)
        out=np.zeros_like(reaction,dtype=float)
        for _ in range(5):
            predicted=reaction-out
            excess=np.abs(predicted[:,:,:2]).sum(2)-margin[:,None]*predicted[:,:,2]
            direction=np.concatenate((np.sign(predicted[:,:,:2]),
                -np.broadcast_to(margin[:,None,None],(n,4,1))),axis=2)
            step=np.maximum(excess,0.)*support/np.maximum(1.,(direction**2).sum(2))
            out+=distribute(direction*step[:,:,None])
        out*=gain[:,None,None]
        return out*np.minimum(1.,cap/np.maximum(1.e-8,np.linalg.norm(out,axis=2).max(1)))[:,None,None]


class CommandHandoff(Rollout):
    def __init__(self, reference, impulse, settings):
        super().__init__(reference, True, load_brake=True, impulse=impulse)
        self.settings=settings
        self.last=np.zeros((len(settings),3))
        self.active=np.zeros(len(settings),bool)

    def cts_brake_command(self,command,age,vel,omega,heading_error,plant):
        walking=age<0
        self.last[walking]=command[walking]
        entry=np.flatnonzero((age==0)&(self.settings[:,0]>0))
        if len(entry):
            q,dq=plant.joints()
            _,load=foot_sample(plant.robot,plant.scene.entities[0],plant.feet)
            right=self.goal[entry,1]<0
            q=np.where(right[:,None],mirror_joints(q[entry]),q[entry])
            dq=np.where(right[:,None],mirror_joints(dq[entry]),dq[entry])
            load=np.where(right[:,None],load[entry][:,[1,0,3,2]],load[entry])
            x=np.column_stack((q,.022*dq,.05*np.clip(load/120,0,1)))
            for i,point in zip(entry,x):
                d=int(self.goal[i,0]<0)
                gap=np.linalg.norm(self.impulse.bank[0][:,d]-point,axis=1)
                k=gap.argmin()
                if gap[k]>self.impulse.support_radius[k,d]:
                    self.active[i]=True
                    self.params[i,0]=self.settings[i,1]
        ids=np.flatnonzero(self.active&(age>=0))
        scale=np.maximum(0.,1.-age[ids]*.02/self.settings[ids,0])
        command[ids]=self.last[ids]*scale[:,None]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('actor','reference','seed','policy','out'):
        p.add_argument(name,type=Path)
    p.add_argument('--settings',type=Path)
    p.add_argument('--distance-references',type=Path,help='Matched primary, load-brake and 100 Hz left trials')
    p.add_argument('--encoder')
    p.add_argument('--video-start',type=int,default=0,choices=range(8))
    mode=p.add_mutually_exclusive_group()
    mode.add_argument('--ramp',action='store_true',help='Blend the final cruise command into capture')
    mode.add_argument('--friction',action='store_true',help='Regulate the measured pad reaction')
    mode.add_argument('--fast',action='store_true',help='React inside the existing physical substeps')
    mode.add_argument('--balanced',action='store_true',help='Cancel the fast catch torque about the vertical axis')
    mode.add_argument('--two-catch',type=Path,help='Use the established two-landing forward brake')
    mode.add_argument('--pad-capture',action='store_true',help='Match ground velocity in swing and early stance')
    mode.add_argument('--vertical-catch',action='store_true',help='Shape the early vertical braking impulse')
    mode.add_argument('--rear-receive',action='store_true',help='Land the diagonal rear partner under a loaded forefoot')
    mode.add_argument('--predict-receive',action='store_true',help='Synchronize rear descent to predicted front contact')
    mode.add_argument('--diagonal-transfer',action='store_true',help='Transfer braking shear along the reloaded diagonal')
    mode.add_argument('--seat-support',action='store_true',help='Register airborne stance feet at actual floor contact')
    mode.add_argument('--contact-dynamics',action='store_true',help='Use the current stance-constrained mass matrix')
    mode.add_argument('--rear-placement',action='store_true',help='Take over the airborne rear leg with a timed landing')
    mode.add_argument('--traction-dynamics',action='store_true',help='Constrain the predicted friction demand at each loaded pad')
    mode.add_argument('--support-handoff',action='store_true',help='Hold the outgoing stance until both incoming pads take load')
    mode.add_argument('--incremental-contact',action='store_true',help='Predict pad changes around the last applied torque')
    mode.add_argument('--forefoot-placement',action='store_true',help='Retract the arriving forefoot and latch its measured touchdown')
    mode.add_argument('--payload-wrench',action='store_true',help='Use the actual loaded center of mass and weight in force allocation')
    args=p.parse_args()
    imp.KNOTS=imp.FINE_KNOTS
    with np.load(args.seed) as data: primary=dict(data)
    policy=Policy()
    study_type=FrictionMargin if args.friction else CommandHandoff if args.ramp else Study
    if args.payload_wrench:
        study_type=PayloadWrench
    if args.fast or args.balanced:
        from functools import partial
        from go2_diagonal_fast_catch import FastCatch
        study_type=partial(FastCatch,balance_yaw=args.balanced)
    if args.rear_receive or args.predict_receive or args.diagonal_transfer:
        from functools import partial
        from go2_diagonal_rear_receive import RearReceive
        study_type=partial(RearReceive,anticipate=args.predict_receive or args.diagonal_transfer,transfer=args.diagonal_transfer)
    if args.vertical_catch:
        from go2_diagonal_vertical_catch import VerticalCatch
        study_type=VerticalCatch
    if args.seat_support:
        from go2_diagonal_rear_receive import SupportAcquisition
        study_type=SupportAcquisition
    if args.contact_dynamics or args.traction_dynamics or args.incremental_contact:
        from functools import partial
        from go2_diagonal_contact_dynamics import ContactDynamics
        study_type=partial(ContactDynamics,traction=args.traction_dynamics or args.incremental_contact,incremental=args.incremental_contact)
    if args.rear_placement or args.forefoot_placement:
        from functools import partial
        from go2_diagonal_rear_placement import RearPlacement
        study_type=partial(RearPlacement,forefoot=args.forefoot_placement)
    if args.support_handoff:
        from go2_diagonal_rear_receive import SupportHandoff
        study_type=SupportHandoff
    if args.pad_capture:
        from go2_diagonal_pad_capture import PadCapture
        study_type=PadCapture
    if args.two_catch:
        from functools import partial
        from go2_diagonal_two_catch import TwoCatch
        with np.load(args.two_catch) as archive:
            profile={k:archive[k] for k in ('two_catch','catch_shape')}
        study_type=partial(TwoCatch,profile=profile)
    with np.load(args.policy) as data:
        policy.load_state_dict({k:torch.from_numpy(data[k]) for k in policy.state_dict()})
    if args.settings:
        with np.load(args.settings) as data: cfg=np.tile(np.repeat(data['settings'],2,axis=0),(8,1))
        res=Residual(32,primary,policy,0,0.,impact=True)
        replay(args.actor,args.out,imp.STARTS,args.encoder,study_type(args.reference,res,cfg),args.video_start)
        return
    profiles=np.array([(0.,0.,0.),*[(g,h,55.) for g in (0.,70.,200.) for h in (-50.,0.,50.) if g or h]])
    if args.ramp:
        profiles=np.array([(0.,.06,0.),*[(r,b,0.) for r in (.04,.08,.12) for b in (.02,.04,.06)]])
    if args.friction:
        profiles=np.array([(0.,0.,0.),*[(mu,g,80.) for mu in (.28,.46,.64) for g in (.6,1.4)]])
    if args.fast:
        profiles=np.array([(0.,0.,0.),*[(g,t,cap) for g,cap in ((50.,5.),(160.,12.),(320.,20.)) for t in (0.,.018)]])
    if args.balanced:
        profiles=np.array([(0.,0.,0.),*[(g,t,cap) for g,cap in ((12.,2.),(26.,4.),(50.,6.)) for t in (.006,.018)]])
    if args.two_catch:
        profiles=np.array([(0.,0.,0.),*[(g,t,.11) for g in (.2,.55,1.) for t in (.06,.23)]])
    if args.pad_capture:
        profiles=np.array([(0.,.06,0.),*[(g,t,c) for g,c in ((.4,4.),(1.4,9.),(3.,15.)) for t in (.04,.10)]])
    if args.vertical_catch:
        profiles=np.array([(0.,.20,19.5),*[(h,t,19.5) for h in (-.010,-.004,.004,.010) for t in (.16,.24)]])
    if args.rear_receive or args.predict_receive or args.diagonal_transfer:
        profiles=np.array([(0.,0.,0.),*[(g,s,c) for g,c in ((35.,25.),(85.,55.),(150.,85.)) for s in (.35,.70)]])
    if args.seat_support:
        profiles=np.array([(0.,.04,0.),*[(h,t,g) for h in (.002,.009) for t in (.025,.055) for g in (.55,1.)]])
    if args.contact_dynamics or args.traction_dynamics or args.incremental_contact:
        profiles=np.array([(0.,.01,0.),*[(g,r,c) for g,c in ((.35,7.),(.7,10.),(1.,14.)) for r in (.004,.016)]])
    if args.rear_placement or args.forefoot_placement:
        profiles=np.array([(0.,0.,0.),*[(h,b,s) for h in (.035,.065) for b in (.45,.95) for s in (.25,.65)]])
    if args.support_handoff:
        profiles=np.array([(5.,.10,0.),*[(f,t,g) for f in (5.,20.) for t in (.075,.14) for g in (.35,.85)]])
    if args.payload_wrench:
        profiles=np.array([(0.,0.,0.),(1.,0.,0.),(0.,1.,0.),(1.,1.,0.),(0.,0.,1.),(.5,.5,1.),(1.,1.,1.)])
    cfg=np.tile(np.repeat(profiles,2,axis=0),(8,1))
    rng=np.random.default_rng(2721)
    starts=[(w+int(rng.choice([-1,1])),h+rng.uniform(-.012,.012)) for w,h in imp.STARTS]
    plant=imp.Plant(len(cfg)//2)
    actor=imp.DiagonalPolicy(args.actor)
    measurements=[]
    for reflected in (False,True):
        res=Residual(len(cfg),primary,policy,0,0.,impact=True)
        out=args.out/('reflected' if reflected else 'original')
        replay(args.actor,out,[s for s in starts for _ in profiles],brake_study=study_type(args.reference,res,cfg),
               plant=plant,policy=actor,left_only=True,reflect_left_warmup=reflected)
        with (out/'braking.csv').open() as stream: rows=list(csv.DictReader(stream))
        keys=('slip_mm','max_cycle_net_deg','final_distance_cm','peak_distance_cm','stand_ok')
        measurements.extend(np.array([[float(r[k]) for k in keys] for r in rows]).reshape(8,len(profiles),2,5))
    m=np.array(measurements)
    bound=m[:,:1,:,2:4]
    if args.distance_references:
        with np.load(args.distance_references) as archive:
            reference=archive['metrics']
        np.testing.assert_array_equal(reference[:,2],m[:,0])
        bound=reference[:,:2,:,2:4].min(1,keepdims=True)
    feasible=(m[:,:,:,2:4]<=bound).all(3)&(m[:,:,:,4]>0)
    severity=np.maximum(m[:,:,:,0]/10,m[:,:,:,1]/.25)
    passed=feasible&(severity<=1)
    choice=[]
    for d in (0,1):
        def rank(j):
            # Keep whole-episode success first, then prioritize the targeted
            # slip error subject to a penalty for each distance/Stand regression.
            return (passed[:,j,d].sum(),-np.mean(severity[:,j,d]+2.*~feasible[:,j,d]))
        choice.append(max(range(len(profiles)),key=rank))
    print('left selection',choice,'passes',passed.sum(0).tolist(),flush=True)
    np.savez_compressed(args.out/'settings.npz',settings=profiles[choice],metrics=m,profiles=profiles)


if __name__=='__main__':
    main()
