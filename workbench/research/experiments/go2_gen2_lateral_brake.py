"""Oppose residual lateral momentum during a direct side reversal."""
import numpy as np

if __package__:
    from .go2_repair_response import horizontal, thrust
else:
    from go2_repair_response import horizontal, thrust


class LateralBrake:
    def __init__(self):
        self.previous = 0.
        self.active = False

    def update(self, sample, command):
        lateral = command[1] if command[0] == 0 else 0.
        if self.previous*lateral < 0.:
            self.active = True
        self.previous = lateral
        speed = horizontal(sample)[1]
        if speed*lateral >= 0.:
            self.active = False
        if not self.active:
            return np.zeros(12)
        # A lateral ground reaction can compound outward roll. Fade from
        # 10 to 13 degrees using only the delivered angular observation.
        roll, pitch, _ = sample.rpy[0]
        wx, wy, wz = sample.omega[0]
        rate = wx + np.tan(pitch)*(np.sin(roll)*wy + np.cos(roll)*wz)
        adverse = np.sign(lateral)*np.rad2deg(roll+.06*rate)
        reserve = np.clip((13.-adverse)/3., 0., 1.)
        force = np.clip(-45.*speed, -12., 12.) * reserve
        offset = thrust(sample, force)
        return offset / max(1., float(abs(offset).max())/.075)
