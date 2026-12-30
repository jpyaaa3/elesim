"""Static gravity feedforward for the two measured section angles, closed claw."""
from xml.etree import ElementTree
import numpy as np
from scipy.spatial.transform import Rotation

TICK = 2*np.pi/4096


def xyz(element, key='xyz'):
    return np.fromstring(element.get(key), sep=' ')


class GravityOffset:
    def __init__(self, model, target, kp):
        root = ElementTree.parse(model).getroot()
        self.mass = {}
        for link in root.findall('link'):
            inertia = link.find('inertial')
            self.mass[link.get('name')] = (float(inertia.find('mass').get('value')),
                                           xyz(inertia.find('origin')))
        self.chain = []
        for joint in root.findall('joint'):
            origin = joint.find('origin')
            self.chain.append((joint.find('parent').get('link'), joint.find('child').get('link'),
                               xyz(origin), Rotation.from_euler('xyz',xyz(origin,'rpy')).as_matrix()))
        self.target = target[2:12].copy()
        self.stiffness = np.array([kp[2],kp[7]])/5

    def ticks(self, pose):
        # Reconstruct equal curvature from two shaft readings, not ten encoders.
        angles = np.rint(pose[2:12].reshape(2,5).sum(axis=1)/TICK)*TICK
        transforms = {'plate': (np.zeros(3),np.eye(3))}
        moments = np.zeros(10)
        pivots = []
        for parent, child, origin, fixed in self.chain:
            pos, rot = transforms[parent]
            pos = pos + rot@origin
            rot = rot@fixed
            if child == 'wedge':
                rot = rot@Rotation.from_euler('x',pose[1]).as_matrix()
            if child.startswith('node'):
                pivots.append((pos,rot[:,1]))
                rot = rot@Rotation.from_euler('y',angles[int(child[4:])//5]/5).as_matrix()
            transforms[child] = pos, rot
            mass, local = self.mass[child]
            com = pos + rot@local
            for j,(pivot,axis) in enumerate(pivots):
                dx,dy,_ = com-pivot
                moments[j] += mass*9.81*(dx*axis[1]-dy*axis[0])
        return np.rint(-moments.reshape(2,5).mean(axis=1)/self.stiffness/TICK).astype(int)
