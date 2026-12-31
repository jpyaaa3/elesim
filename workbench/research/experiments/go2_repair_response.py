"""Constrained joint corrections on the frozen gait, in one measured environment.

Velocity response uses a second, inward perturbation of the same observation
history. Both passes see the same previous action. The actor's actual command
stays at the D0 value. Only the bounded joint difference goes to the plant.
"""
import numpy as np
import torch

from elesim_sim.robot.go2.home_gait.equations import LEG_ORDER, JOINT_ORDER, mirror


def horizontal(sample):
    yaw = sample.rpy[0,2]
    s,c = np.sin(yaw),np.cos(yaw)
    return np.array([[c,s],[-s,c]]) @ sample.world_velocity[0,:2]


def thrust(sample, force):
    """Hip/thigh/calf J transpose against lateral force on loaded feet only."""
    w = np.maximum(0.,sample.loads[0]-5.)
    weight = np.sqrt(w)
    fy = -weight/max(weight.sum(),1.)*force
    fy = np.clip(fy,-.1*w,.1*w)
    hip, thigh, calf = sample.q[0].reshape(3,4)
    depth = .213*(np.cos(thigh)+np.cos(thigh+calf))
    reach = -.213*(np.sin(thigh)+np.sin(thigh+calf))
    sine = np.sin(hip)
    left = np.array([1.,-1.,1.,-1.])
    tau = np.r_[(depth*np.cos(hip)-.0955*left*sine)*fy,
                sine*reach*fy, -.213*np.sin(thigh+calf)*sine*fy]
    return tau/20.


class JointResponse:
    def __init__(self, config, reflected):
        self.cfg = config
        self.reflected = reflected
        self.last = np.zeros(12)
        self.entry = np.zeros(2)
        self.v = np.zeros(2)
        self.age = 0
        self.log = []
        self.adjust = np.zeros(2)

    @torch.inference_mode()
    def direction(self, gait, axis):
        # Change the same physical channel across the available five frames.
        frame = gait.frames.copy()
        j = 6+axis
        step = .01 if axis == 2 else .04
        frame[:,:,j] -= np.clip(frame[:,:,j],-step,step)
        if self.reflected:
            frame[:,:,:9] *= [-1,1,-1,1,-1,1,1,-1,-1]
            for i in (9,21,33):
                frame[:,:,i:i+12] = mirror(frame[:,:,i:i+12])
        h = torch.from_numpy(frame)
        actor = gait.diagonal_actor
        latent = actor.student_encoder(h.flatten(1))
        shifted = actor.actor(torch.cat((latent,h[:,-1]),dim=1)).numpy()
        if self.reflected:
            shifted = mirror(shifted)
        return .25*(gait.action-shifted)[0,JOINT_ORDER]

    def step(self, sample, gait, u, baseline):
        lateral = float(u[1])
        self.v += .12*(horizontal(sample)-self.v)
        term = np.zeros(12)
        self.age += 1
        amount = force = 0.
        if lateral and (not u[0] or self.cfg.get('variable')):
            same = lateral*u[2]
            idx = 0 if same>0 else 1 if same==0 else 2
            scale = self.cfg.get('multiply',[1.,1.,1.])[idx]
            if self.cfg.get('variable'):
                # Response magnitudes for low-speed turns converge as the
                # translational component shrinks. Interpolate in command space.
                blend = np.clip((abs(lateral)-.13)/.22,0.,1.)
                scale = (.38 if u[0] else (.52,.43,.36)[idx]*(1.-blend)+scale*blend)
            ramp = min(1.,self.age/15.)
            error = (abs(lateral)-np.sign(lateral)*self.v[1])
            amount = np.clip((self.cfg.get('response',0.)+self.adjust[0])*scale +
                             self.cfg.get('feedback',0.)*error,0.,8.)*ramp
            if amount:
                term = self.direction(gait,1)*amount
            force = np.clip(np.sign(lateral)*((self.cfg.get('force',0.)+self.adjust[1])*scale+
                        self.cfg.get('force_gain',0.)*error),-8.,8.)*ramp
            if force:
                term += thrust(sample,force)
        if self.cfg.get('variable'):
            # The baseline loses a few cm/s reversing slowly and undershoots
            # yaw on shallow left bends. Limit both terms to that regime.
            x, _, yaw = u
            ramp = min(1., self.age/15.)
            if -.52 < x < 0:
                term += ramp * .72 * self.direction(gait,0)
            if yaw and abs(yaw)<.66 and ((x>0 and yaw>0) or (lateral and not x)):
                boost = .58
                if lateral:
                    boost = .58 * np.clip((abs(yaw)-.41)/.15,0.,1.)
                elif x>.55:
                    boost += .55
                if boost:
                    term += ramp * boost * self.direction(gait,2)
        raw = term+baseline
        goal = np.clip(raw,-.04,.04)
        self.last += np.clip(goal-self.last,-.01,.01)
        if self.cfg.get('include_action',True):
            gait.action[0] += 4*self.last[LEG_ORDER]
        self.log.append(np.r_[self.v,amount,force,raw,self.last])
        return self.last.copy()
