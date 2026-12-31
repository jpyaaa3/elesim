"""Offline corrections for a sign change during a pure CTS pivot.

Keep the delivered command and the five physical frames intact. Submit only
a joint-space proposal to the original combined position and slew limiter.
"""
from collections import deque

import numpy as np
import torch

from elesim_sim.robot.go2.home_gait.equations import JOINT_ORDER, mirror

if __package__:
    from .go2_repair_response import JointResponse
else:
    from go2_repair_response import JointResponse


@torch.inference_mode()
def anchor_difference(gait, reflected):
    """Evaluate the same history in the frame of the original direction."""
    frames = gait.frames.copy()
    if reflected:
        frames[:,:,:9] *= [-1,1,-1,1,-1,1,1,-1,-1]
        for j in (9,21,33):
            frames[:,:,j:j+12] = mirror(frames[:,:,j:j+12])
    h = torch.from_numpy(frames)
    actor = gait.diagonal_actor
    latent = actor.student_encoder(h.flatten(1))
    action = actor.actor(torch.cat((latent,h[:,-1]),dim=1)).numpy()
    if reflected:
        action = mirror(action)
    return .25*(action-gait.action)[0,JOINT_ORDER]


class ReversePivotResponse(JointResponse):
    """Drop-in response for the optional, separately named reversal trial."""

    def __init__(self,config,reflected):
        super().__init__(config,reflected)
        self.variant = config['reverse_pivot']
        if self.variant not in ('history','rate'):
            raise ValueError('unregistered reverse pivot correction')
        self.headings = deque(maxlen=13)
        self.reset_turn()

    def reset_turn(self):
        self.initial = self.previous = 0.
        self.reversed = False
        self.clear_rate()

    def clear_rate(self):
        self.headings.clear()
        self.integral = self.amount = 0.

    def rate_probe(self,sample,yaw):
        # Wait until the five command frames agree. Estimate change in
        # measured heading over at most 240 ms, with no phase clock.
        self.headings.append(sample.rpy[0,2])
        if len(self.headings)<7:
            return 0.
        delta = self.headings[-1]-self.headings[0]
        rate = np.arctan2(np.sin(delta),np.cos(delta))/(.02*(len(self.headings)-1))
        error = abs(yaw)-np.sign(yaw)*rate
        self.integral = np.clip(self.integral+.02*error,0.,.10)
        # JointResponse.direction uses a .01 normalized inward yaw
        # perturbation, equivalent to .04 rad/s. Never change the request.
        steps = np.clip((error+self.integral)/.04,0.,4.)
        self.amount += .35*(steps-self.amount)
        return self.amount

    def step(self,sample,gait,u,baseline):
        x,y,yaw = u
        if x or y or not yaw:
            self.reset_turn()
        else:
            sign = np.sign(yaw)
            if not self.initial:
                self.initial = sign
            if self.previous*sign<0.:
                self.reversed = True
                self.clear_rate()
            self.previous = sign
            if self.reversed:
                if self.variant=='history':
                    anchor = bool(self.initial<0.)
                    if anchor!=self.reflected:
                        baseline = baseline+anchor_difference(gait,anchor)
                else:
                    amount = self.rate_probe(sample,yaw)
                    if amount:
                        baseline = baseline+amount*self.direction(gait,2)
        return super().step(sample,gait,u,baseline)
