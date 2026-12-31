"""Synchronized 25 fps post-scan pivot comparisons from original physics poses."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from . import go2_compound_movie as base
from .go2_repair_pivot import read, summarize


NAMES = {'gated': 'REJECTED TO MPC', 'direct': 'MPC DIRECT', 'delayed': 'DELAYED MPC',
         'hold': 'STATIONARY', 'repair': 'SUPPORTED ENTRY', 'reject': 'REFUSED, HOLD',
         'handoff': 'HOME TO MPC'}
RESIDUAL = {'return':'LOADED RETURN', 'anchor':'CENTER HOLD', 'yaw':'YAW TRACKING',
            'rate':'YAW GAIN 6', 'settle':'YAW + LOAD FEEDBACK',
            'anticipate':'PRE-BRAKE DAMPING', 'stride':'SWING LEAD'}


class Panel:
    def __init__(self, path, initial, names):
        self.a = a = read(path, initial)
        self.summary = summarize(path, a)
        self.title = RESIDUAL.get(json.loads(str(a['pins'])).get('strategy'),NAMES[str(a['path'])])
        links = list(a['links'])
        if set(links) != set(names) or 'frame_tick' not in a:
            raise ValueError(f'{path}: missing original model poses')
        order = [links.index(name) for name in names]
        self.xyz = a['link_pos'][:, order]
        quats = a['link_quat'][:, order]
        if (quats.shape != self.xyz.shape[:-1]+(4,) or not np.isfinite(self.xyz).all()
                or not np.allclose(np.linalg.norm(quats, axis=2), 1., atol=1e-4)):
            raise ValueError(f'{path}: invalid 25 Hz data')
        self.rot = Rotation.from_quat(quats[..., [1, 2, 3, 0]].reshape(-1, 4)).as_matrix().reshape(
            *self.xyz.shape[:-1], 3, 3)
        np.testing.assert_allclose(self.rot[:, names.index('base')],
                                   Rotation.from_euler('xyz', a['rpy'][::4], degrees=True).as_matrix(), atol=1e-5)
        self.yaw = np.rad2deg(np.unwrap(np.deg2rad(a['rpy'][:, 2])))-a['rpy'][0, 2]
        self.last = None

    def paint(self, gl, objects, index, frame):
        a, row = self.a, self.summary
        j = min(frame, len(self.xyz)-1)
        k = 4*j
        status = str(a['phase'][min(k, row['ticks']-1)]).upper()
        if row['blocked'] >= 0 and k >= row['blocked']:
            status = 'HOLD'
        elif row['tail'] >= 0 and k >= row['tail']:
            status = 'STAND' if k>=row['tail']+100 and np.all(a['stand'][k-99:k+1]) else 'BRAKE'
            if (row['path']=='handoff' and status=='BRAKE' and a['planted'][k]
                    and a['writer'][min(k,row['ticks']-1)]=='MPC'
                    and a['pose'][min(k,row['ticks']-1)]=='stand'):
                status = 'MPC STAND'
        elif row['first_mpc'] >= 0 and k >= row['first_mpc']:
            status = 'MPC'
        stopped = frame>=len(self.xyz) or (frame==j==len(self.xyz)-1 and row['fault'])
        if stopped:
            status = 'FAULT' if row['fault'] else 'END'
        color = base.DANGER if status=='FAULT' else base.COLORS[index]
        canvas = np.full((base.HEIGHT, base.W, 3), base.INK, np.uint8)
        base.label(canvas, self.title, 18, 35, color, .75, 2)
        base.label(canvas, f'{k/100:.2f} s', 520, 35, size=.65)
        step = int(a['entry_leg'][min(k, row['ticks']-1)])
        if step >= 0 and status == 'ENTRY':
            status += '   '+('FL','FR','RL','RR')[step]
        base.label(canvas, status, 18, 65, color)
        base.label(canvas, f'Yaw change  {self.yaw[k]:+.1f} deg', 316, 65)
        if self.last is None or frame == j:
            self.last = base.mesh.render(gl, objects, self.xyz[j], self.rot[j], a['pos'][0])
        canvas[base.TOP:base.TOP+base.H] = self.last
        if stopped:
            y = base.TOP+base.H
            cv2.rectangle(canvas, (0, y-35), (base.W, y), base.INK, -1)
            fault = row['fault'].replace('GPU MPC produced no finite force trajectory', 'No finite MPPI solution')
            base.label(canvas, f"Stopped at {row['ticks']/100:.2f} s   {fault}", 18, y-10, color, .52)
        base.label(canvas, f"Roll {a['rpy'][k,0]:+.1f} deg    Pitch {a['rpy'][k,1]:+.1f} deg", 18, 492)
        readings = '   '.join(f'{v:.0f}' for v in a['loads'][k]) if k else 'pending'
        base.label(canvas, f'FL  FR  RL  RR    /    {readings} N', 18, 524, base.DIM, .53)
        canvas[base.TOP-5:base.TOP] = color
        canvas[:, :2] = base.INK
        return canvas


def render(paths, snapshot, out, model, from_tick=0):
    names = base.model_links(model)
    initial = dict(np.load(snapshot, allow_pickle=False))
    trials = [Panel(path, initial, names) for path in paths]
    if len({(p.summary['seed'], p.summary['mu']) for p in trials}) != 1:
        raise ValueError('Use the same solver seed and foot friction for each view')
    if not 1 <= len(trials) <= 3:
        raise ValueError('Expected one to three panels')
    start = from_tick//4
    if from_tick < 0 or from_tick%4 or any(start>=len(p.xyz) for p in trials):
        raise ValueError('start at one common measured frame')
    width = base.W*len(trials)
    base.mesh.W, base.mesh.H = base.W, base.H
    gl = base.mesh.gl_context()
    gl.glMatrixMode(0x1701)
    gl.glScalef(base.mesh.ct.c_float(.86), base.mesh.ct.c_float(.86), base.mesh.ct.c_float(1.))
    gl.glMatrixMode(0x1700)
    objects = base.mesh.geometry(gl, model/'robot.urdf', names)
    objects = [(i, b, m, (.53,.56,.59) if names[i].startswith(('plate','housing','wedge','node')) else c)
               for i, b, m, c in objects]
    frames = max(len(p.xyz) for p in trials)-start
    out.parent.mkdir(exist_ok=True, parents=True)
    temp = out.with_suffix('.partial.mp4')
    cmd = ['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pix_fmt','bgr24','-s',f'{width}x{base.HEIGHT}',
           '-r','25','-i','-','-an','-vcodec','libx264','-preset','veryfast','-crf','17','-threads','2',
           '-pix_fmt','yuv420p','-movflags','+faststart',str(temp)]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as enc:
        for frame in range(start,start+frames):
            panels = [p.paint(gl, objects, i, frame) for i, p in enumerate(trials)]
            enc.stdin.write(np.hstack(panels).tobytes())
        enc.stdin.close()
        if enc.wait():
            raise RuntimeError('ffmpeg failed')
    probe = subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-count_frames',
                                     '-show_entries','stream=width,height,r_frame_rate,nb_read_frames',
                                     '-of','json',str(temp)])
    stream = json.loads(probe)['streams'][0]
    if (stream['r_frame_rate']!='25/1' or int(stream['nb_read_frames'])!=frames
            or stream['width']!=width or stream['height']!=base.HEIGHT):
        raise ValueError(stream)
    temp.replace(out)
    print(out, stream)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('paths', nargs='+', type=Path)
    parser.add_argument('--model', type=Path, default=base.MODEL)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--snapshot', required=True, type=Path)
    parser.add_argument('--from-tick',type=int,default=0)
    args = parser.parse_args()
    render(args.paths, args.snapshot, args.out, args.model,args.from_tick)
