"""Show old D0 and frozen D2 runs, with explicit FK provenance for film-less D0."""
import argparse
import csv
import json
from pathlib import Path
import subprocess
from xml.etree import ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

from . import go2_compound_movie as movie
from .go2_compound_audit import fingerprint
from .go2_compound_score import velocity
from .go2_compound_transitions import write_table
from .go2_repair_audit import match


def fk(states, arm_names, arm0, names):
    """Use the measured base position, attitude and all twelve joint positions."""
    n = len(states)
    pos, rot = {'base': states[:,1:4]}, {'base': Rotation.from_euler(
        'xyz',states[:,4:7],degrees=True).as_matrix()}
    values = {f'{leg}_{joint}_joint':states[:,20+4*j+i]
              for j,joint in enumerate(('hip','thigh','calf'))
              for i,leg in enumerate(('FL','FR','RL','RR'))}
    values.update({k:np.full(n,q) for k,q in zip(arm_names,arm0)})
    joints = ET.parse(movie.MODEL/'robot.physics.urdf').findall('joint')
    while joints:
        size = len(joints)
        for j in joints.copy():
            parent,child = (j.find(tag).get('link') for tag in ('parent','child'))
            if parent not in pos:
                continue
            origin = j.find('origin')
            xyz,angles = (np.fromstring(origin.get(key, '0 0 0'),sep=' ') for key in ('xyz','rpy'))
            pos[child] = pos[parent]+rot[parent]@xyz
            rot[child] = rot[parent]@Rotation.from_euler('xyz',angles).as_matrix()
            if j.get('type') != 'fixed':
                axis = np.fromstring(j.find('axis').get('xyz'),sep=' ')
                delta = values[j.get('name')][:,None]*axis
                if j.get('type') == 'revolute':
                    rot[child] = rot[child]@Rotation.from_rotvec(delta).as_matrix()
                elif j.get('type') == 'prismatic':
                    pos[child] += (rot[child]@delta[:,:,None])[:,:,0]
                else:
                    raise ValueError('Unknown joint type')
            joints.remove(j)
        if len(joints) == size:
            raise ValueError('Unresolved joint tree')
    return np.stack([pos[k] for k in names],axis=1),np.stack([rot[k] for k in names],axis=1)


def pair(before, after, names):
    if not match(before,after):
        raise ValueError('Mismatched initial state, arm or schedule')
    direct = movie.Trial.read(after,names)
    with np.load(before) as z, np.load(after) as ref:
        if z['pos'].size or z['quat'].size or str(z['fault']):
            raise ValueError('Expected complete D0 with no recorded link poses')
        rows,c = z['rows'],json.loads(str(z['case']))
        if len(rows) != len(direct.rows) or c['n'] != direct.release:
            raise ValueError('Unmatched duration')
        arm_names, arm0 = ref['arm_joint_names'], z['arm0']
        pos,rot = fk(rows[::4],arm_names,arm0,names)
        measured,angles = fk(direct.rows[::4],arm_names,arm0,names)
    ids = [i for i,s in enumerate(names) if s == 'base' or s.startswith(('FL_', 'FR_', 'RL_', 'RR_'))]
    xyz_error = abs(measured[:,ids]-direct.poses[:,ids]).max()
    rot_error = abs(angles[:,ids]-direct.rotations[:,ids]).max()
    feet = [names.index(k+'_foot') for k in ('FL','FR','RL','RR')]
    discrepancy = abs(pos[:,feet]-rows[::4,44:56].reshape(-1,4,3)).max()
    print('D2 validation, D0 telemetry',xyz_error,rot_error,discrepancy,flush=True)
    if max(xyz_error,rot_error) > 1.e-5 or discrepancy > .003:
        raise ValueError('Reconstruction verification failed')
    data = dict(case=c['name'],frames=len(pos),path='D0',release_s=c['n']/100,
                end_s=(len(rows)-1)/100,foot_coordinate_difference_m=discrepancy,
                fk_check_on_D2_xyz_m=xyz_error,fk_check_on_D2_rot_matrix=rot_error)
    return movie.Trial(before,c,rows,pos,rot,'',c['n'],velocity(rows),data),direct


def render(root, prior, name, label, note):
    folder = root/'sequential'
    paths = [prior/'results'/(name.replace('-D2-','-D0-')+'.npz'),root/'results'/(name+'.npz')]
    with (folder/'trials.csv').open(newline='') as f:
        audit = {r['name']:r for r in csv.DictReader(f)}
    records = [audit[p.stem] for p in paths]
    if not all(fingerprint(p)==d['sha256'] for p,d in zip(paths,records)):
        raise ValueError('Source changed after scoring')
    out = folder/(label+'.mp4')
    if out.exists():
        raise FileExistsError(out)
    names = movie.model_links(movie.MODEL)
    trials = pair(*paths,names)
    mesh = movie.mesh
    mesh.W,mesh.H = movie.W,movie.H
    gl = mesh.gl_context()
    gl.glMatrixMode(0x1701)
    gl.glScalef(mesh.ct.c_float(.86),mesh.ct.c_float(.86),mesh.ct.c_float(1.))
    gl.glMatrixMode(0x1700)
    objects = mesh.geometry(gl,movie.MODEL/'robot.urdf',names)
    objects = [(i,b,m,(.53,.56,.59) if names[i].startswith(('plate','housing','wedge','node'))
                else c) for i,b,m,c in objects]
    frames = trials[0].frames
    width = movie.W*2
    temp = out.with_suffix('.partial.mp4')
    command = ['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pix_fmt','bgr24',
               '-s',f'{width}x{movie.HEIGHT}','-r','25','-i','-','-an','-vcodec','libx264',
               '-preset','veryfast','-crf','17','-threads','2','-pix_fmt','yuv420p',
               '-movflags','+faststart',str(temp)]
    labels = ('D0   FK  /  ARM FIXED','D2   RECORDED LINKS')
    with subprocess.Popen(command,stdin=subprocess.PIPE) as encoder:
        for frame in range(frames):
            panels = []
            for i,(t,d) in enumerate(zip(trials, records)):
                card = movie.panel(gl,objects,t,i,frame,(frames-1)*4)
                card[:42,:319] = movie.INK
                movie.label(card,labels[i],18,33,movie.COLORS[i],.64,2)
                missed = d['task_pass']=='False' and 4*frame >= int(d['first_violation'])
                if missed or 4*frame >= len(t.rows)-80:
                    card[437:464] = movie.INK
                    msg = note if missed else 'PASS  /  COMPLETE TRIAL'
                    movie.label(card,msg,18,457,movie.DANGER if missed else movie.COLORS[i],.54)
                panels.append(card)
            encoder.stdin.write(np.hstack(panels).tobytes())
    if encoder.returncode:
        raise RuntimeError('Video encoding failed')
    meta = json.loads(subprocess.check_output([
        'ffprobe','-v','error','-select_streams','v:0','-count_frames','-show_entries',
        'stream=width,height,r_frame_rate,nb_read_frames','-of','json',str(temp)]))['streams'][0]
    if (meta['width'],meta['height'],meta['r_frame_rate'],int(meta['nb_read_frames'])) != (
            width,movie.HEIGHT,'25/1',frames):
        raise ValueError(meta)
    temp.replace(out)
    h = fingerprint(out)
    write_table(out.with_suffix('.csv'),[dict(t.summary,label=label,sha256=d['sha256'],
                movie_sha256=h,first_violation=d['first_violation'],verdict=d['task_pass'])
                for label,t,d in zip(labels,trials,records)])
    print(out,meta)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('prior', type=Path)
    parser.add_argument('example', choices=('success','loss'))
    args = parser.parse_args()
    if args.example=='success':
        render(args.root,args.prior,'T00r0-D2-AE','old-T-success',
               'MISS   /   LATERAL TRACKING   86.65%   AT  2.10 s')
    else:
        render(args.root,args.prior,'T01r1-D2-WE','old-T-loss',
               'MISS   /   STAND REVOKED  6.72 - 6.81 s  (90 ms)')
