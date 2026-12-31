"""Synchronous 1x comparison of two measured Home trials, with no controller import.

Video-free R records include all base and leg coordinates. Reconstruct the
visual assembly by URDF forward kinematics, validate against the four measured
sole centers, and hold the ideal Home arm at the recorded initial pose. If
25 Hz links were captured, use those directly after the cross-check.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

from . import go2_compound_movie as video
from ..experiments.go2_compound_regression import SHIFTS
from .go2_repair_home import inspect
from .go2_repair_home_manual import inspect as manual

LEGS = ('FL','FR','RL','RR')


def poses(model, names, rows, arm):
    physics = ET.parse(model/'robot.physics.urdf')
    joints = physics.findall('joint')
    q = {leg+'_'+part+'_joint': rows[:, 20+4*i+j] for i, part in enumerate(('hip','thigh','calf'))
         for j, leg in enumerate(LEGS)}
    arm_names = [j.get('name') for j in joints if j.get('type') != 'fixed' and j.get('name') not in q]
    if len(arm_names) != 14 or arm_names[:2] != ['j_plate_housing', 'j_housing_wedge']:
        raise ValueError('unexpected Home arm order')
    q.update({k:np.full(len(rows), a) for k, a in zip(arm_names, arm, strict=True)})
    pos = {'base':rows[:, 1:4]}
    rot = {'base':Rotation.from_euler('xyz', rows[:, 4:7], degrees=True).as_matrix()}
    for joint in sorted(joints, key=lambda j: names.index(j.find('child').get('link'))):
        origin = joint.find('origin')
        p, c = [joint.find(k).get('link') for k in ('parent', 'child')]
        if p not in pos or c in pos:
            raise ValueError('invalid robot tree')
        xyz = np.fromstring(origin.get('xyz', '0 0 0'), sep=' ')
        rpy = np.fromstring(origin.get('rpy', '0 0 0'), sep=' ')
        pos[c] = pos[p] + rot[p]@xyz
        rot[c] = rot[p] @ Rotation.from_euler('xyz', rpy).as_matrix()
        if joint.get('type') == 'fixed':
            continue
        angle = q[joint.get('name')]
        axis = np.fromstring(joint.find('axis').get('xyz'), sep=' ')
        if joint.get('type') == 'prismatic':
            pos[c] += (rot[c]@axis)*angle[:, None]
        elif joint.get('type') == 'revolute':
            rot[c] = rot[c] @ Rotation.from_rotvec(angle[:, None]*axis).as_matrix()
        else:
            raise ValueError('unsupported joint')
    return np.stack([pos[k] for k in names], axis=1), np.stack([rot[k] for k in names], axis=1)


def verify_feet(names, pos, rot, rows):
    ids = [names.index(l+'_foot') for l in LEGS]
    sole = pos[:, ids]-.002*rot[:, ids][..., 0]
    delta = np.max(abs(sole-rows[:, 44:56].reshape(-1,4,3)))
    if not delta <= 1.e-5:
        raise ValueError(f'recorded feet disagree with assembly by {delta} m')
    return float(delta)


def slip_curve(rows):
    feet = rows[:, 44:56].reshape(-1,4,3)[:, :, :2]
    contact = rows[:, 10:14] > 1.
    fresh = np.ones_like(contact)
    fresh[1:] = ~(contact[1:] & contact[:-1])
    anchor = np.maximum.accumulate(np.where(fresh, np.arange(len(rows))[:, None], 0), 0)
    drift = np.linalg.norm(feet-feet[anchor, np.arange(4)], axis=-1)
    return 1000*np.maximum.accumulate(drift.max(1))


class Side:
    def __init__(self, path, model, names):
        self.path = path
        with np.load(path, allow_pickle=False) as z:
            self.case = case = json.loads(str(z['case']))
            if case.get('r_research_arm') or case.get('domain'):
                raise ValueError('only fixed Home data supported')
            self.rows, self.arm = z['rows'], z['arm0']
            self.identity = {k:z[k] for k in ('arm0','stand','mu')}
            self.segments = []
            if case.get('suite') == 'R':
                self.identity.update({k:z[k] for k in ('history0','r_heading')})
                self.metric = inspect(path)
                heading = float(z['r_heading'])
            elif case.get('segments') and z['pos'].size:
                key, duration = case['segments'][0]
                self.segments = [r for r in manual(z) if 'begin' in r]
                if not self.segments:
                    raise ValueError('manual request was never recorded')
                self.metric = self.segments[0]
                case.update(n=duration, key=key, r_mode='manual '+key, split='teleop')
                heading = np.deg2rad(self.rows[0, 6])
                self.identity['start_links'] = z['pos'][0]
            else:
                raise ValueError('expected R or filmed manual trial')
            self.fault = str(z['fault'])
            self.n = case['n']
            self.last = len(self.rows)-1
            if not np.array_equal(self.rows[:, 0], np.arange(self.last+1)) or not np.isfinite(self.rows).all():
                raise ValueError('corrupt telemetry')
            self.poses, self.rot = poses(model, names, self.rows[::4], self.arm)
            self.proof = {'name':path.name, 'sha256':sha256(path.read_bytes()).hexdigest(),
                          'fk_sole_err_m':verify_feet(names, self.poses, self.rot, self.rows[::4]),
                          'source':'FK from measured legs, arm0'}
            if z['pos'].size:
                idx = [list(z['links']).index(j) for j in names] if 'links' in z else np.arange(len(names))
                xyz, quat = z['pos'][:, idx], z['quat'][:, idx]
                rot = Rotation.from_quat(quat[:, :, [1,2,3,0]].reshape(-1, 4)).as_matrix()
                rot = rot.reshape(len(xyz), len(names), 3, 3)
                self.proof.update(source='recorded links', measured_sole_err_m=verify_feet(
                    names, xyz, rot, self.rows[::4]), fk_links_err_m=float(abs(self.poses-xyz).max()),
                    fk_rotation_err=float(abs(self.rot-rot).max()))
                self.poses, self.rot = xyz, rot
            self.yaw = np.rad2deg(np.unwrap(np.deg2rad(self.rows[:, 6]))-heading)
            self.yaw -= 360*round(self.yaw[0]/360)
            self.slip = np.full(len(self.rows),np.nan)
            segments = self.segments or [dict(begin=0,end=self.n,final=self.last,key=case['key'])]
            for segment in segments:
                a,b,c = (segment[k] for k in ('begin','end','final'))
                if segment['key'] in SHIFTS:
                    sole = self.rows[a:c+1,44:56].reshape(-1,4,3)[:,:,:2]
                    drift = np.linalg.norm(sole-sole[0],axis=2).max(1)
                    self.slip[a:c+1] = 1000*np.maximum.accumulate(drift)
                elif b <= c:
                    last = min(b+220,c)
                    self.slip[b:last+1] = slip_curve(self.rows[b:last+1])
                    self.slip[last+1:c+1] = self.slip[last]

    def display(self, t):
        metric = self.metric
        mode, key, stop = self.case['r_mode'], self.case['key'], self.n
        if self.segments:
            metric = next(s for s in reversed(self.segments) if t >= s['begin'])
            key, stop = metric['key'], metric['end']
            mode = 'manual '+('Ctrl '+key[1] if key in SHIFTS else key)
        status = 'TRAVEL' if t < stop else 'BRAKE'
        if key in SHIFTS and (t < stop or not self.segments and stop == self.last):
            status = 'BODY SHIFT'
        if self.segments and t < metric['begin'] + round(100*(metric.get('entry_s') or 0.)):
            status = 'ENTRY'
        if metric.get('stand_s') is not None and t >= stop+round(100*metric['stand_s']):
            status = 'STAND'
        if 'brake timeout' in metric.get('reasons','') and t >= stop+222:
            status = 'BRAKE TIMEOUT'
        return mode, key, stop, status

    def paint(self, gl, objects, frame, tag):
        j = min(frame, self.last//4)
        t, row = j*4, self.rows[j*4]
        card = np.full((video.HEIGHT, video.W, 3), video.INK, np.uint8)
        color = video.COLORS[0 if tag == 'BEFORE' else 2]
        label = video.label
        mode, key, stop, status = self.display(t)
        label(card, tag, 18, 35, color, .73, 2)
        label(card, mode.upper().replace('_', ' '), 163, 34, video.LIGHT, .68)
        label(card, f'{t/100:.2f} s   1x', 475, 34, video.LIGHT, .63)
        if status == 'BRAKE TIMEOUT':
            color = video.DANGER
        if frame >= self.last//4 and self.fault:
            status, color = 'HALT  '+self.fault[:32], video.DANGER
        label(card, status, 18, 66, color, .57)
        if key not in SHIFTS or self.segments:
            label(card, f'Brake request {stop/100:.2f} s', 393, 66, video.DIM, .53)
        card[video.TOP:video.TOP+video.H] = video.mesh.render(
            gl, objects, self.poses[j], self.rot[j], row[1:4])
        label(card, f'Yaw  {self.yaw[t]:+.2f} deg', 18, 495, video.LIGHT, .59)
        value = '-' if np.isnan(self.slip[t]) else f'{self.slip[t]:.2f} mm'
        title = 'Anchor drift' if key in SHIFTS else 'Peak brake slip'
        if key not in SHIFTS and t > stop+220:
            title = 'Slip by 2.2 s'
        label(card, f'{title}  {value}', 296, 495, video.LIGHT, .56)
        for i, leg in enumerate(LEGS):
            f = row[10+i]
            label(card, f'{leg}  {f:.0f} N', 18+155*i, 526, video.DIM if f <= 1. else color, .51)
        return card


def render(paths, dest, lead, model=video.MODEL):
    names = video.model_links(model)
    sides = [Side(p, model, names) for p in paths]
    before, after = sides
    for k in ('key','cmd','n','tail','split','segments','seed','wait','phase','heading','source','half','settle','mu'):
        if before.case.get(k) != after.case.get(k):
            raise ValueError(f'unmatched {k}')
    for k in before.identity:
        np.testing.assert_array_equal(before.identity[k], after.identity[k])
    np.testing.assert_array_equal(before.rows[0], after.rows[0])
    shared = min(s.last for s in sides)+1
    np.testing.assert_array_equal(before.rows[:shared, 56:], after.rows[:shared, 56:])
    start = max(0, min(before.n, shared-1)//4-round(lead*25)) if lead else 0
    end = max(s.last for s in sides)//4+1
    mesh = video.mesh
    mesh.W, mesh.H = video.W, video.H
    gl = mesh.gl_context()
    gl.glMatrixMode(0x1701)
    gl.glScalef(mesh.ct.c_float(.86),mesh.ct.c_float(.86),mesh.ct.c_float(1.))
    gl.glMatrixMode(0x1700)
    objects = mesh.geometry(gl, model/'robot.urdf', names)
    objects = [(i,b,m,(.53,.56,.59) if names[i].startswith(('plate','housing','wedge','node')) else c)
               for i,b,m,c in objects]
    dest.parent.mkdir(exist_ok=True, parents=True)
    tmp = dest.with_suffix('.partial.mp4')
    cmd = ['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','bgr24','-s',
           f'{2*video.W}x{video.HEIGHT}', '-r','25','-i','-','-an','-c:v','libx264',
           '-preset','veryfast','-crf','17','-threads','2','-pix_fmt','yuv420p',
           '-movflags','+faststart',str(tmp)]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as enc:
        for frame in range(start, end):
            panels = [s.paint(gl, objects, frame, t) for s,t in zip(sides, ('BEFORE','AFTER'))]
            enc.stdin.write(np.hstack(panels).tobytes())
        enc.stdin.close()
        if enc.wait():
            raise RuntimeError('ffmpeg failed')
    args = ['ffprobe','-v','error','-select_streams','v:0','-count_frames',
            '-show_entries','stream=width,height,r_frame_rate,nb_read_frames','-of','json',str(tmp)]
    stream = json.loads(subprocess.check_output(args))['streams'][0]
    if stream['r_frame_rate'] != '25/1' or int(stream['nb_read_frames']) != end-start:
        raise ValueError(stream)
    tmp.replace(dest)
    proof = dict(sources=[s.proof for s in sides], start_tick=start*4, last_tick=(end-1)*4,
                 stream=stream, sha256=sha256(dest.read_bytes()).hexdigest())
    dest.with_suffix('.json').write_text(json.dumps(proof, indent=1, allow_nan=False)+'\n')
    print(dest, proof, flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('paths', type=Path, nargs=2)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--lead', type=float, default=0., help='preceding seconds, zero for full clip')
    args = p.parse_args()
    render(args.paths, args.out, args.lead)
