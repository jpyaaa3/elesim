"""Shadow Pilot's stationary hug checks without censoring physical outcomes."""
import numpy as np
from scipy.spatial.transform import Rotation


def pose(robot):
    p = robot.get_pos().cpu().numpy().astype(float)
    q = robot.get_quat().cpu().numpy()
    return p, Rotation.from_quat(q[:, [1, 2, 3, 0]]).as_matrix()


class BodyMonitor:
    def __init__(self, start, node, rows, offset):
        self.p, self.r = start
        self.node = node
        self.offset = offset
        self.reference = np.array([row.get('measured_xy_mm', row['xy_mm']) for row in rows])
        self.axis = self.world_xy(self.reference)
        self.first = np.full(len(rows), -1)
        self.at_stop = np.zeros((len(rows), 3))
        self.peak = np.zeros_like(self.at_stop)

    def world_xy(self, xy):
        local = np.column_stack((xy[:, 1]-self.offset, -xy[:, 0], np.zeros(len(xy)))) / 1000.
        body = local @ self.node[:3, :3].T + self.node[:3, 3]
        return (self.p + np.einsum('nij,nj->ni', self.r, body))[:, :2]

    def sample(self, tick, current, active):
        p, r = current
        dp = np.linalg.norm(p-self.p, axis=1)*1000
        turn = np.rad2deg(np.arccos(np.clip((np.einsum('nij,nij->n', r, self.r)-1)/2, -1, 1)))
        frame = r @ self.node[:3, :3]
        normal = frame[:, :, 2]
        delta = self.axis - (p + r @ self.node[:3, 3])[:, :2]
        if (abs(normal[active, 2]) < .9).any():
            raise ValueError('Unsupported cylinder axis')
        z = -(delta * normal[:, :2]).sum(1)/normal[:, 2]
        local = np.einsum('nji,nj->ni', frame, np.column_stack((delta,z)))
        xy = np.column_stack((-local[:, 1]*1000, local[:, 0]*1000+self.offset))
        values = np.column_stack((dp, turn, np.linalg.norm(xy-self.reference, axis=1)))
        stop = active & (self.first < 0) & (values > [3., .5, 4.]).any(1)
        self.first[stop] = tick
        self.at_stop[stop] = values[stop]
        np.maximum(self.peak, values, out=self.peak, where=active[:, None])

    def report(self, rows):
        for i, row in enumerate(rows):
            row.update(body_stop_tick=int(self.first[i]))
            for j, key in enumerate(('translation_mm','rotation_deg','drift_mm')):
                row['peak_'+key] = self.peak[i,j]
                row['stop_'+key] = self.at_stop[i,j] if self.first[i]>=0 else None


def settle(scene, robot, obj, dofs, home, node, rows, offset, tensor, *, half_height=.55):
    robot.control_dofs_position(home, dofs_idx_local=dofs)
    for _ in range(400):
        scene.step()
    p,r = pose(robot)
    err = (robot.get_dofs_position(dofs_idx_local=dofs)-home).abs().amax(0).tolist()
    speeds = [v.norm(dim=1).max().item() for v in (robot.get_vel(),robot.get_ang())]
    print('stand', p[0], r[0], 'speeds', speeds, 'home error', err, flush=True)
    if speeds[0] > .01 or speeds[1] > .05 or p[:,2].min() < .2:
        raise ValueError('Stand not settled')
    robot.set_dofs_position(home, dofs_idx_local=dofs, zero_velocity=False)
    obj.set_quat(tensor(np.tile([1.,0.,0.,0.], (len(rows),1))))
    monitor = BodyMonitor(pose(robot), node, rows, offset)
    xy = monitor.world_xy(np.array([row.get('actual_xy_mm', row['xy_mm']) for row in rows]))
    return monitor, np.column_stack((xy,np.full(len(rows),half_height)))


class PlantedReplay:
    """Exercise the installed Sim's post-parking stance feedback on settled lanes."""

    def __init__(self, robot, urdf, legs, monitor):
        from xml.etree import ElementTree
        from elesim_sim.robot.go2.locomotion.kinematics import GO2_STAND_Q
        from elesim_sim.robot.go2.planted_stance import PlantedStanceHold

        model = ElementTree.parse(urdf)
        limits = [model.find(f"./joint[@name='{name}']/limit") for name in GO2_STAND_Q]
        self.lower, self.upper = (np.array([float(j.get(k)) for j in limits]).reshape(4, 3)
                                  for k in ('lower', 'upper'))
        self.legs = legs
        self.feet = [robot.get_link(name+'_foot').idx_local for name in ('FL','FR','RL','RR')]
        self.holds = [PlantedStanceHold(list(GO2_STAND_Q.values()), p, Rotation.from_matrix(r))
                      for p, r in zip(monitor.p, monitor.r, strict=True)]

    def step(self, robot, tick, tensor):
        if tick == 0 or tick % 5:
            return
        xyz, rot = pose(robot)
        loads = robot.get_links_net_contact_force()[:, self.feet, 2].cpu().numpy()
        for i, hold in enumerate(self.holds):
            if np.all(loads[i] > 5.):
                hold.update(xyz[i], Rotation.from_matrix(rot[i]), .05, self.lower+.04, self.upper-.04)
        q = np.stack([hold.command for hold in self.holds])
        robot.control_dofs_position(tensor(q), dofs_idx_local=self.legs)
