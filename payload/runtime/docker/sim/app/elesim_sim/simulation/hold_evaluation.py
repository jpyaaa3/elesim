"""Independent cylinder evaluation. Object truth never enters Pilot planning."""
import math
import numpy as np
from elesim_protocol.hug_linear import END_TOLERANCE_M
from scipy.spatial.transform import Rotation
from .contact_metrics import (
    arm_contact_fault_mask, arm_pair_rules, assembly_contact_pairs,
    camera_side_axes_from_frames, classify_faces,
)
from .genesis.solved_contacts import SolvedFrameReader, read_contacts
from .grasp_metrics import HoldTracker, cylinder_clearance

SETTINGS=dict(dt=.01,hold_duration_s=5.,lift_clearance_m=.02,hold_slip_m=.01,
    hold_contact_fraction=.8,lift_roll_target_rad=0.,lift_roll_tolerance_rad=math.radians(5),
    face_force_min_n=.01,face_margin_m=.001,face_normal_tolerance=.15)


def array(raw):
    if hasattr(raw,'detach'):raw=raw.detach().cpu().numpy()
    return np.asarray(raw)


class HoldEvaluation:
    def __init__(self, *, radius_m=.05, height_m=1.1, roll_bounds=(-math.pi, math.pi)):
        if not all(math.isfinite(v) and v > 0 for v in (radius_m, height_m)):
            raise ValueError('Cylinder dimensions must be finite and positive')
        self.roll_bounds = roll_bounds
        self.radius_m = radius_m
        self.height_m = height_m
        self.ident = None
    def reset(self,ident):
        self.ident=ident;self.count=0;self.hits=0;self.reference=None;self.confirm=0
        self.grasp=False;self.fault=False;self.succeeded=False
        self.wrong_face=False;self.physical_fault=False;self.joint_indices=None
        self.topology_entities = None
        self.hold=None
        self.report=dict(id=ident,scope='Sim contact evaluation; unavailable on Robot',success=False)
    def update(self,*,dt,clearance,floor,touch,proper,actual,command,relative,forbidden=False,physical_fault=False,
               c_bend_sign=-1):
        if self.hold is None:
            self.hold = HoldTracker(1, dict(SETTINGS, dt=dt, c_bend_sign=c_bend_sign,
                                           lift_roll_target_rad=math.pi if c_bend_sign == 1 else 0.))
        physical_fault |= self.hold.c_bend_sign != c_bend_sign
        self.wrong_face=bool(forbidden);self.physical_fault|=bool(physical_fault)
        self.fault|=bool(physical_fault)
        grasp=all(touch) and proper and not forbidden and actual[2]*c_bend_sign>0 and actual[3]*c_bend_sign>0 and not self.fault
        self.confirm=self.confirm+1 if grasp else 0
        self.grasp|=self.confirm*dt>=.2
        valid_linear=abs(actual[0])<=END_TOLERANCE_M and abs(command[0])<=END_TOLERANCE_M
        result=self.hold.update(np.array([clearance]),np.array([floor]),np.array([touch]),
            np.asarray([actual]),np.array([self.fault]),np.asarray([relative]),np.array([not valid_linear or forbidden]))
        self.count=int(self.hold.count[0]);fraction=float(self.hold.fraction()[0])
        slip=float(self.hold.maximum_slip[0])
        self.succeeded=bool(self.grasp and result[0])
        self.report.update(success=self.succeeded and not self.fault,hold_s=self.count*dt,
            contact_fraction=fraction,clearance_m=float(clearance),slip_m=slip,forbidden=self.fault,
            wrong_face=self.wrong_face,physical_fault=self.physical_fault)
        return dict(self.report)
    @staticmethod
    def _contacts(entity):
        raw = entity.get_contacts(exclude_self_contact=False, is_padded=True)
        fields = ('valid_mask', 'link_a', 'link_b', 'normal', 'position', 'force_a')
        if 'penetration' in raw:
            fields += ('penetration',)
        valid = raw['valid_mask']
        if not getattr(valid, 'is_cuda', False):
            return {key: array(raw[key]) for key in fields}
        import torch
        # Gather once using a shared index. Pack bytes so integer link IDs and
        # contact values keep their original precision across the host transfer.
        indices = valid.reshape(-1).nonzero().flatten()
        columns = []
        layout = []
        for key in fields[1:]:
            source = raw[key]
            width = 3 if key in ('normal', 'position', 'force_a') else 1
            rows = source.reshape(-1, width).index_select(0, indices).contiguous()
            columns.append(rows.view(torch.uint8))
            layout.append((key, width, rows.element_size()*width, source.dtype))
        packed = torch.cat(columns, dim=1).cpu()
        values = {'valid_mask': np.ones(len(packed), dtype=bool)}
        offset = 0
        for key, width, size, dtype in layout:
            values[key] = packed[:, offset:offset+size].clone(memory_format=torch.contiguous_format).view(dtype).numpy()
            if width == 1:
                values[key] = values[key].reshape(-1)
            offset += size
        return values

    def _prepare_topology(self, robot, obj):
        if (self.topology_entities is not None and self.topology_entities[0] is robot
                and self.topology_entities[1] is obj):
            return
        self._reader = SolvedFrameReader.create(robot, obj)
        self.names = {link.name: link for link in robot.links}
        if not {'camera', 'node9', 'gripper_base'} <= self.names.keys():
            raise RuntimeError('hold evaluator needs camera/node9/gripper model')
        self.robot_links = {link.idx: link for link in robot.links}
        self.object_links = {link.idx for link in obj.links}
        # The last slot also represents any external entity added to the scene.
        size = max(*self.robot_links, *self.object_links) + 2
        self.roles = np.zeros(size, dtype=int)
        self.objects = np.zeros(size, dtype=bool)
        self.objects[list(self.object_links)] = True
        segment_two = {f'node{i}' for i in range(5, 10)} | {
            'gripper_base', 'gripper_claw_left', 'gripper_claw_right'}
        for name, link in self.names.items():
            self.roles[link.idx] = (1 if name.startswith('node') and name[4:].isdigit()
                and int(name[4:]) < 5 else 2 if name in segment_two else 4 if name == 'camera' else 3)
        self.assembly_pairs = assembly_contact_pairs({name: link.idx for name, link in self.names.items()})
        # Indices can be sparse for composite scenes. Bound the dense lookup.
        self.pair_rules = None
        if size <= 512:
            adjacency = np.zeros((size, size), dtype=bool)
            for a, b in self.assembly_pairs:
                adjacency[a, b] = adjacency[b, a] = True
            ids = np.arange(size)
            self.pair_rules = arm_pair_rules(self.roles, self.objects, ids[:, None], ids, adjacency)
        frame_names = [n for n in ('node9', 'camera', 'gripper_base', 'gripper_claw_left', 'gripper_claw_right')
                       if n in self.names]
        self._anchor_frame = frame_names.index('gripper_base')
        self._frame_indices = np.array([self.names[n].idx_local for n in frame_names])
        self._frames = np.tile(np.eye(4), (len(self._frame_indices), 1, 1))
        self._frames_by_name = dict(zip(frame_names, self._frames))
        self.joint_names = ('j_plate_housing', 'j_housing_wedge', 'j_wedge_node0',
                            *(f'j_node{i}_node{i+1}' for i in range(9)))
        self.joint_indices = None
        self.topology_entities = robot, obj

    def measure_arm(self, mover, obj):
        """Take one measurement before Genesis clears contacts on pose restore."""
        self._prepare_topology(mover.entity, obj)
        snapshot = self._reader.read_with_joints() if self._reader is not None else None
        if snapshot is None:
            return mover.get_dofs_position(), None
        joints, solved = snapshot
        positions = np.asarray(joints, dtype=float).reshape(-1)[mover.dofs_idx_local]
        return positions, solved

    def _physical_fault(self, robot, obj, measured_joints, rr=None):
        self._prepare_topology(robot, obj)
        if rr is None:
            solved = self._reader.read() if self._reader is not None else None
            pair = solved[1] if solved is not None else read_contacts(robot, obj)
            rr = pair[0] if pair is not None else self._contacts(robot)
        mask = arm_contact_fault_mask(rr, self.roles, self.objects, self.assembly_pairs,
                                      pair_rules=self.pair_rules)
        faults = bool(mask.any())
        if faults and 'fault_contacts' not in self.report:
            # Derived fault evidence only. Never publish contact/object XYZ to
            # the planner through this independent evaluation channel.
            detail=[]
            for i in np.flatnonzero(mask)[:8]:
                labels=[]
                for key in ('link_a','link_b'):
                    index = int(rr[key].reshape(-1)[i])
                    link = self.robot_links.get(index)
                    labels.append(link.name if link else 'target' if index in self.object_links else 'environment')
                force = rr['force_a'].reshape(-1, 3)[i:i+1]
                depth = rr['penetration'].reshape(-1)[i] if 'penetration' in rr else 0.
                detail.append(dict(links=labels, force_n=float(np.linalg.norm(force)), penetration_m=float(depth)))
            self.report['fault_contacts']=detail
        if measured_joints is not None and all(name in measured_joints for name in self.joint_names):
            q = np.asarray([measured_joints[name] for name in self.joint_names])
        else:
            if self.joint_indices is None:
                self.joint_indices = [int(np.asarray(robot.get_joint(name).dofs_idx_local).item())
                                      for name in self.joint_names]
            q = array(robot.get_dofs_position(dofs_idx_local=self.joint_indices)).reshape(12)
        spread=np.ptp(q[2:].reshape(2,5),axis=1)
        joint_fault=bool(not np.isfinite(q).all() or bool(np.any(spread>.05))
            or bool(np.any(abs(q[2:])>math.pi/5+.025)) or not -0.13-.003<=q[0]<=.003
            or not self.roll_bounds[0]-.03 <= q[1] <= self.roll_bounds[1]+.03)
        self.report.update(joint_spread_rad=spread.tolist(),joint_bounds_fault=joint_fault)
        return faults or joint_fault

    def sample_home(self, robot, obj, measured_joints=None, solved=None):
        robot_contacts = None if solved is None else solved[1][0]
        self.physical_fault |= self._physical_fault(robot, obj, measured_joints, robot_contacts)
        self.report.update(forbidden=self.physical_fault, physical_fault=self.physical_fault)
        return dict(self.report)

    def _object_contacts(self, values, positions, quats, axes):
        """Gather admissible rows in solve order, then rotate all faces together."""
        la, lb = values['link_a'].reshape(-1), values['link_b'].reshape(-1)
        normals = values['normal'].reshape(-1, 3)
        force = np.linalg.norm(values['force_a'].reshape(-1, 3), axis=1)
        floor = wrong = False
        rows, links, outward, directions, segments = [], [], [], [], []
        for i in np.flatnonzero(values['valid_mask']):
            # Keep the scalar rejection tests. A NaN force must not disappear
            # through a positive-threshold filter.
            if force[i] <= 1e-4:
                continue
            a, b = int(la[i]), int(lb[i])
            if a in self.robot_links and b in self.object_links:
                link, normal = self.robot_links[a], -normals[i]
            elif b in self.robot_links and a in self.object_links:
                link, normal = self.robot_links[b], normals[i]
            else:
                floor = True
                continue
            if force[i] <= SETTINGS['face_force_min_n']:
                continue
            name = link.name
            if name.startswith('node') and name[4:].isdigit():
                segment = int(name[4:]) >= 5
            elif name.startswith('gripper'):
                segment = True
            else:
                wrong = True
                continue
            rows.append(i)
            links.append(link.idx_local)
            directions.append(axes[name])
            outward.append(normal)
            segments.append(segment)
        if not rows:
            return [False, False], wrong, floor
        proper, bad = classify_faces(
            values['position'].reshape(-1, 3)[rows], np.asarray(outward),
            positions[links], quats[links], np.asarray(directions),
            margin=SETTINGS['face_margin_m'], normal_tolerance=SETTINGS['face_normal_tolerance'])
        distal = np.asarray(segments)
        touch = [bool((proper & ~distal).any()), bool((proper & distal).any())]
        return touch, wrong or bool(bad.any()), floor

    def sample(self,robot,obj,actual,command,dt,measured_joints=None,solved=None):
        self._prepare_topology(robot, obj)
        if solved is None and self._reader is not None:
            solved = self._reader.read()
        if solved is not None:
            fields, pair = solved
        else:
            fields = (robot.get_links_pos(), robot.get_links_quat(), obj.get_pos(), obj.get_quat())
            pair = read_contacts(robot, obj)
        positions, quats, pos, quat = (array(field).reshape(shape) for field, shape in
                                       zip(fields, ((-1, 3), (-1, 4), (3,), (4,))))
        # One SciPy call preserves the normalized per-link rotations, including
        # the gripper anchor used for slip. Every pose still comes from this tick.
        rotations = Rotation.from_quat(quats[self._frame_indices][:, [1, 2, 3, 0]]).as_matrix()
        self._frames[:, :3, :3] = rotations
        self._frames[:, :3, 3] = positions[self._frame_indices]
        axes = camera_side_axes_from_frames(self._frames_by_name)
        rr, values = pair if pair is not None else (self._contacts(robot), self._contacts(obj))
        touch, wrong, floor = self._object_contacts(values, positions, quats, axes)
        faults = self._physical_fault(robot, obj, measured_joints, rr)
        clearance=float(cylinder_clearance(pos,quat,self.radius_m,self.height_m))
        anchor = self.names['gripper_base'].idx_local
        relative = rotations[self._anchor_frame].T @ (pos - positions[anchor])
        return self.update(dt=dt,clearance=clearance,floor=floor,touch=touch,proper=not wrong,
            c_bend_sign=int(axes["node9"][2]), actual=actual,command=command,relative=relative,forbidden=wrong,physical_fault=faults)
