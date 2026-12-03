"""A closed square of four measured straight legs and four pure left pivots."""
import numpy as np


class SquareLap:
    side_m = .4
    corners = np.array([[1.,0.],[1.,1.],[0.,1.],[0.,0.]])*side_m
    directions = np.array([[1.,0.],[0.,1.],[-1.,0.],[0.,-1.]])

    def __init__(self):
        self.phase = 'idle'
        self.corner = 0
        self.until = 100
        self.last_yaw = None
        self.angle = 0.
        self.events = []

    def command(self, tick, xy, quat):
        w,x,y,z = quat
        yaw = np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z))
        if self.phase == 'idle':
            if tick < self.until:
                return (0.,0.,0.)
            self.origin = xy.copy()
            self.basis = np.array([[np.cos(yaw),-np.sin(yaw)],[np.sin(yaw),np.cos(yaw)]])
            self.last_yaw = yaw
            self.phase = 'walk'
        self.angle += np.arctan2(np.sin(yaw-self.last_yaw),np.cos(yaw-self.last_yaw))
        self.last_yaw = yaw
        position = (xy-self.origin)@self.basis
        if self.phase == 'walk':
            remaining = self.corners[self.corner]-position
            if remaining@self.directions[self.corner] > 0:
                return (.20,0.,0.)
            self.events.append(dict(tick=tick,corner=self.corner+1,event='leg_end',
                                    xy_m=position.tolist(),yaw_rad=float(self.angle)))
            self.phase = 'before_turn'
            self.until = tick+35
        if self.phase == 'before_turn' and tick>=self.until:
            if self.corner==3:
                self.target_angle = 2*np.pi
            else:
                delta = self.corners[self.corner+1]-position
                bearing = np.arctan2(delta[1],delta[0])
                reference = (self.corner+1)*np.pi/2
                self.target_angle = reference+np.arctan2(np.sin(bearing-reference),np.cos(bearing-reference))
            self.phase = 'turn'
        if self.phase == 'turn':
            if self.angle < self.target_angle:
                return (0.,0.,.15)
            self.events.append(dict(tick=tick,corner=self.corner+1,event='turn_end',
                                    xy_m=position.tolist(),yaw_rad=float(self.angle)))
            self.corner += 1
            self.until = tick+(150 if self.corner==4 else 35)
            self.phase = 'final_stop' if self.corner==4 else 'before_leg'
        if self.phase == 'before_leg' and tick>=self.until:
            self.phase = 'walk'
            return (.20,0.,0.)
        if self.phase == 'final_stop' and tick>=self.until:
            self.phase = 'done'
        return (0.,0.,0.)

    def result(self, trace):
        position=(trace[-1,:2]-self.origin)@self.basis
        tilt=np.rad2deg(np.arccos(np.clip(1-2*(trace[:,4]**2+trace[:,5]**2),-1,1)))
        return dict(phase=self.phase,side_m=self.side_m,corners_reached=self.corner,
                    end_xy_m=position.tolist(),closure_mm=float(np.linalg.norm(position)*1000),
                    rotation_deg=float(np.rad2deg(self.angle)),events=self.events,
                    final_speed_mm_s=float(np.linalg.norm(trace[-25:,7:9],axis=1).mean()*1000),
                    max_tilt_deg=float(tilt.max()),fall=bool(tilt.max()>=60 or trace[:,2].min()<.15))
