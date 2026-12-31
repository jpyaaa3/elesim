"""Offline level-floor experiment. Guide the swing diagonal during CTS braking."""
import numpy as np

if __package__:
    from .go2_repair_finish import LEG_ORDER, _reaction_torque
else:
    from go2_repair_finish import LEG_ORDER, _reaction_torque


class CaptureReach:
    """Latch only the diagonal already in flight. Never lift or retarget a stance leg."""

    def __init__(self, *, lower_hind):
        self.lower_hind = lower_hind
        self.legs = set()
        self.tick = -1

    def step(self, age, sample, command):
        if age != self.tick + 1:
            raise ValueError("nonconsecutive brake samples")
        self.tick = age
        delta = np.zeros(12)
        if age >= 24:
            self.legs.clear()
            return delta
        feet = sample.feet[0]
        loads = sample.loads[0]
        pitch, yaw = sample.rpy[0, 1:]
        if not np.isfinite(np.r_[feet.ravel(), loads, sample.rpy[0], sample.pos[0],
                                 sample.q[0], sample.world_velocity[0], command]).all():
            raise ValueError("invalid capture observation")
        forward = np.array([np.cos(yaw), np.sin(yaw), 0.])
        speed = sample.world_velocity[0] @ forward
        if age == 0 and command[0] > 0. and speed > .5 and pitch >= np.deg2rad(4.):
            fore = int(np.argmin(loads[:2]))
            hind = 3-fore
            if max(loads[fore], loads[hind]) <= 5. < min(loads[fore^1], loads[hind^1]):
                self.legs = {fore, hind} if self.lower_hind else {fore}
        self.legs = {i for i in self.legs if loads[i] <= 5.}
        if not self.legs or not np.any(loads > 5.):
            return delta
        floor = np.median(feet[loads > 5., 2])
        force = np.zeros((4, 3))
        for i in self.legs:
            height = feet[i, 2] - floor
            if i < 2:
                # Reserve 100 ms of forward travel past the nominal hip.
                reach = (feet[i]-sample.pos[0]) @ forward
                gap = .193 + .10*np.clip(speed, 0., .9) - reach
                force[i] = forward * np.clip(65.*gap, 0., 6.) * np.clip(height/.012, 0., 1.)
            elif age >= 4:
                # Allow the initial toe clearance before seeking rear support.
                force[i, 2] = -np.clip(200.*(height-.003), 0., 8.)
        torque = _reaction_torque(sample.q[0, LEG_ORDER].reshape(4, 3),
                                  sample.rot[0].apply(force))
        # Preserve the 20 Nm/rad CTS gain and the downstream motor limits.
        envelope = min(1., age/2., (24-age)/4.)
        delta[LEG_ORDER] = envelope*np.clip(torque.ravel(), -1., 1.)/20.
        return delta
