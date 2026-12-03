"""Independent D100 physical evaluation; object truth never enters Pilot planning."""
import math
import numpy as np
from elesim_protocol.hug_linear import END_TOLERANCE_M
from scipy.spatial.transform import Rotation
from .contact_metrics import camera_side_axes_from_frames, classify_faces,assembly_contact_pairs,arm_contact_faults
from .grasp_metrics import HoldTracker, cylinder_clearance

SETTINGS=dict(dt=.01,hold_duration_s=5.,lift_clearance_m=.02,hold_slip_m=.01,
    hold_contact_fraction=.8,lift_roll_target_rad=0.,lift_roll_tolerance_rad=math.radians(5),
    face_force_min_n=.01,face_margin_m=.001,face_normal_tolerance=.15)


def array(raw):
    if hasattr(raw,'detach'):raw=raw.detach().cpu().numpy()
    return np.asarray(raw)


def rotation(quaternion):
    w,x,y,z=np.asarray(quaternion).reshape(4)
    return Rotation.from_quat([x,y,z,w]).as_matrix()


class HoldEvaluation:
    def __init__(self):self.ident=None
    def reset(self,ident):
        self.ident=ident;self.count=0;self.hits=0;self.reference=None;self.confirm=0
        self.grasp=False;self.fault=False;self.succeeded=False
        self.wrong_face=False;self.physical_fault=False;self.joint_indices=None
        self.topology_entities = None
        self.hold=None
        self.report=dict(id=ident,scope='Sim contact evaluation; unavailable on Robot',success=False)
    def update(self,*,dt,clearance,floor,touch,proper,actual,command,relative,forbidden=False,physical_fault=False):
        self.wrong_face=bool(forbidden);self.physical_fault|=bool(physical_fault)
        self.fault|=bool(physical_fault)
        grasp=all(touch) and proper and not forbidden and actual[2]<0 and actual[3]<0 and not self.fault
        self.confirm=self.confirm+1 if grasp else 0
        self.grasp|=self.confirm*dt>=.2
        if self.hold is None:self.hold=HoldTracker(1,dict(SETTINGS,dt=dt))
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
        values = {key: array(raw[key]) for key in fields}
        if 'penetration' in raw:
            values['penetration'] = array(raw['penetration'])
        return values

    def _prepare_topology(self, robot, obj):
        if (self.topology_entities is not None and self.topology_entities[0] is robot
                and self.topology_entities[1] is obj):
            return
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
        self.joint_names = ('j_plate_housing', 'j_housing_wedge', 'j_wedge_node0',
                            *(f'j_node{i}_node{i+1}' for i in range(9)))
        self.joint_indices = None
        self.topology_entities = robot, obj

    def _physical_fault(self, robot, obj, measured_joints):
        self._prepare_topology(robot, obj)
        rr = self._contacts(robot)
        mask = rr['valid_mask'].reshape(-1)
        roles, objects = self.roles, self.objects
        robot_links, object_links = self.robot_links, self.object_links
        faults = bool(arm_contact_faults(rr, roles, objects, self.assembly_pairs))
        if faults and 'fault_contacts' not in self.report:
            # Derived fault evidence only. Never publish contact/object XYZ to
            # the planner through this independent evaluation channel.
            detail=[]
            for i in np.flatnonzero(mask):
                one={k:rr[k].reshape(-1,3)[i:i+1] for k in ('normal','position','force_a')}
                one.update({k:rr[k].reshape(-1)[i:i+1] for k in ('link_a','link_b','valid_mask')})
                if 'penetration' in rr:one['penetration']=rr['penetration'].reshape(-1)[i:i+1]
                if not arm_contact_faults(one,roles,objects,self.assembly_pairs):continue
                labels=[]
                for key in ('link_a','link_b'):
                    index=int(one[key][0]);link=robot_links.get(index)
                    labels.append(link.name if link else 'target' if index in object_links else 'environment')
                detail.append(dict(links=labels,force_n=float(np.linalg.norm(one['force_a'])),
                    penetration_m=float(one.get('penetration',np.zeros(1))[0])))
                if len(detail)>=8:break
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
            or abs(q[1])>math.pi/2+.03)
        self.report.update(joint_spread_rad=spread.tolist(),joint_bounds_fault=joint_fault)
        return faults or joint_fault

    def sample_home(self, robot, obj, measured_joints=None):
        self.physical_fault |= self._physical_fault(robot, obj, measured_joints)
        self.report.update(forbidden=self.physical_fault, physical_fault=self.physical_fault)
        return dict(self.report)

    def sample(self,robot,obj,actual,command,dt,measured_joints=None):
        positions=array(robot.get_links_pos()).reshape(-1,3)
        quats=array(robot.get_links_quat()).reshape(-1,4)
        self._prepare_topology(robot, obj)
        names = self.names
        frames = {}
        for name in ('node9', 'camera', 'gripper_base', 'gripper_claw_left', 'gripper_claw_right'):
            if name in names:
                index = names[name].idx_local
                frame = np.eye(4)
                frame[:3, :3] = rotation(quats[index])
                frame[:3, 3] = positions[index]
                frames[name] = frame
        axes = camera_side_axes_from_frames(frames)
        robot_links, object_links = self.robot_links, self.object_links
        values = self._contacts(obj)
        valid=values['valid_mask'].reshape(-1);la=values['link_a'].reshape(-1);lb=values['link_b'].reshape(-1)
        normal=values['normal'].reshape(-1,3);position=values['position'].reshape(-1,3)
        force=np.linalg.norm(values['force_a'].reshape(-1,3),axis=1)
        touch=[False,False];wrong=False;floor=False
        for i in np.flatnonzero(valid):
            if force[i]<=1e-4:continue
            a,b=int(la[i]),int(lb[i])
            if a in robot_links and b in object_links:link=robot_links[a];outward=-normal[i]
            elif b in robot_links and a in object_links:link=robot_links[b];outward=normal[i]
            else:floor=True;continue
            if force[i]<=SETTINGS['face_force_min_n']:continue
            name=link.name
            role=(0 if name.startswith('node') and name[4:].isdigit() and int(name[4:])<5 else
                1 if (name.startswith('node') and name[4:].isdigit()) or name.startswith('gripper') else -1)
            if role<0:wrong=True;continue
            proper,bad=classify_faces(position[i],outward,positions[link.idx_local],quats[link.idx_local],axes[name],
                margin=SETTINGS['face_margin_m'],normal_tolerance=SETTINGS['face_normal_tolerance'])
            wrong|=bool(bad);touch[role]|=bool(proper)
        faults = self._physical_fault(robot, obj, measured_joints)
        pos=array(obj.get_pos()).reshape(3);quat=array(obj.get_quat()).reshape(4)
        clearance=float(cylinder_clearance(pos,quat,.05,1.1))
        anchor=names['gripper_base'].idx_local
        relative=rotation(quats[anchor]).T@(pos-positions[anchor])
        return self.update(dt=dt,clearance=clearance,floor=floor,touch=touch,proper=not wrong,
            actual=actual,command=command,relative=relative,forbidden=wrong,physical_fault=faults)
