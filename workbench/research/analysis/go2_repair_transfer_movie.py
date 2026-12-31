"""Real-time manual switches, sampled at 25 Hz from synchronized 100 Hz trials."""
import argparse
import json
from pathlib import Path
import subprocess

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from . import go2_compound_movie as base
from .go2_repair_transfer import analyze, load, write


OWNER = {1: 'MPPI', 2: 'CTS', 3: 'BRAKE'}
TITLES = {'mpc': 'MPPI ONLY', 'mixed': 'ORIGINAL', 'shared': 'SHARED STATE',
          'retained': 'RETAINED MPPI', 'D2': 'CTS + BRAKE'}


def paired(trials):
    if not 1 <= len(trials) <= 3:
        raise ValueError('Expected one to three panels')
    a = trials[0]
    for b in trials[1:]:
        if (any(a['case'][k] != b['case'][k] for k in ('profile', 'key', 'seed', 'edges', 'n'))
                or not np.array_equal(a['u'], b['u']) or not np.array_equal(a['arm0'], b['arm0'])
                or not np.array_equal(a.get('mu'), b.get('mu'))
                or not np.array_equal(a.get('stand'), b.get('stand'))
                or not np.array_equal(a['rows'][0], b['rows'][0])):
            raise ValueError('Use identical command, release, friction and measured start')


class Panel:
    def __init__(self, path, names):
        self.a = a = load(path)
        self.summary = analyze(a)[0]
        self.case = a['case']
        self.path = path
        with np.load(path, allow_pickle=False) as archive:
            # The initial worker recorded authored poses in physics-URDF
            # order. Validate body and all four feet against raw telemetry.
            links = list(archive['links']) if 'links' in archive else names
            pos, quat = archive['pos'], archive['quat']
        frames = a['k']//4+1
        if (sorted(links) != sorted(names) or pos.shape != (frames, len(names), 3)
                or quat.shape != (frames, len(names), 4) or not np.isfinite(pos).all()
                or not np.allclose(np.linalg.norm(quat, axis=2), 1., atol=1.e-5)):
            raise ValueError(f'{path}: requires measured 25 Hz link poses with --film')
        idx = [links.index(n) for n in names]
        self.pos = pos[:, idx]
        self.rot = Rotation.from_quat(quat[:, idx][:, :, [1, 2, 3, 0]].reshape(-1, 4)).as_matrix().reshape(
                frames, len(names), 3, 3)
        body = names.index('base')
        ref = a['rows'][::4]
        np.testing.assert_allclose(self.pos[:, body], ref[:, 1:4], atol=1.e-5, rtol=0.)
        np.testing.assert_allclose(self.rot[:, body],
            Rotation.from_euler('xyz', ref[:, 4:7], degrees=True).as_matrix(), atol=1.e-5, rtol=0.)
        feet = [names.index(leg+'_foot') for leg in ('FL', 'FR', 'RL', 'RR')]
        sole = self.pos[:, feet]-.002*self.rot[:, feet][..., 0]
        np.testing.assert_allclose(sole, ref[:, 44:56].reshape(-1, 4, 3), atol=1.e-5, rtol=0.)
        self.last = None

    def paint(self, gl, objects, frame):
        a, case, total = self.a, self.case, len(self.a['u'])-1
        j = min(frame, len(self.pos)-1)
        t = min(frame*4, a['k'])
        row = a['rows'][t]
        owner = int(a['owner'][min(t, a['k']-1)])
        status = OWNER[owner]
        failed = bool(str(a['fault']) and frame*4 >= a['k'])
        if failed:
            status = 'FAULT'
        elif t >= case['n']+100 and a['rows'][t-99:t+1, 9].all():
            status = 'HOME'
        elif t >= case['n']+50 and a['rows'][t-49:t+1, 9].all():
            status = 'STAND'
        elif row[7]:
            status = 'RECOVERY'
        elif t >= case['n'] and case['path'] == 'D2':
            status = 'BRAKE'
        color = base.DANGER if failed or row[7] else base.COLORS[owner-1]
        card = np.full((base.HEIGHT, base.W, 3), base.INK, np.uint8)
        title = TITLES.get(case['path'], case['path'].upper())
        base.label(card, title, 18, 34, base.LIGHT, .72, 2)
        base.label(card, status, 320, 34, color, .67, 2)
        base.label(card, f'{t/100:.2f} s', 520, 34, base.LIGHT, .66)
        request = ('RELEASE' if t >= case['n'] else case['key'] if row[58] else case['key'][0])
        base.label(card, f'{request}     vx {row[56]:+.2f} m/s     yaw {row[58]:+.2f} rad/s',
                   18, 65, base.DIM, .55)
        x = min(base.W, round(base.W*t/total))
        card[base.TOP-6:base.TOP] = (77, 63, 50)
        if x:
            steps = np.minimum((np.arange(x)*total/base.W).astype(int), a['k']-1)
            card[base.TOP-6:base.TOP, :x] = np.array(base.COLORS)[a['owner'][steps]-1]
        for edge in case['edges']+[case['n']]:
            marker = round(base.W*edge/total)
            card[base.TOP-9:base.TOP, marker-1:marker+2] = base.LIGHT
        if self.last is None or frame == j:
            self.last = base.mesh.render(gl, objects, self.pos[j], self.rot[j], a['rows'][4*j, 1:4])
        card[base.TOP:base.TOP+base.H] = self.last
        if failed:
            reason = str(a['fault']).replace('GPU MPC produced no finite force trajectory', 'MPPI solve failed')
            y = base.TOP+base.H
            cv2.rectangle(card, (0, y-41), (base.W, y), base.INK, -1)
            base.label(card, f'Stopped at {t/100:.2f} s   /   {reason[:42]}', 18, y-13, base.DANGER, .53)
        speed = a['v'][max(0, t-10):t].mean(axis=0) if t else np.zeros(3)
        base.label(card, f'Body    vx {speed[0]:+.2f} m/s     yaw {speed[2]:+.2f} rad/s', 18, 495, base.LIGHT, .56)
        base.label(card, f'Roll {row[4]:+.1f} deg     Pitch {row[5]:+.1f} deg', 18, 527, base.DIM, .55)
        live = sum(a['change'][:min(t+1, case['n'])])
        base.label(card, f'Switches  {live}', 492, 527, base.DIM, .50)
        card[:, :2] = card[:, -2:] = base.INK
        return card


def render(paths, out):
    names = base.model_links(base.MODEL)
    panels = [Panel(p, names) for p in paths]
    paired([p.a for p in panels])
    width, height = len(panels)*base.W, base.HEIGHT
    base.mesh.W, base.mesh.H = base.W, base.H
    gl = base.mesh.gl_context()
    gl.glMatrixMode(0x1701)
    gl.glScalef(base.mesh.ct.c_float(.86), base.mesh.ct.c_float(.86), base.mesh.ct.c_float(1.))
    gl.glMatrixMode(0x1700)
    objects = base.mesh.geometry(gl, base.MODEL/'robot.urdf', names)
    objects = [(i, b, m, (.53, .56, .59) if names[i].startswith(('plate', 'housing', 'wedge', 'node')) else c)
               for i, b, m, c in objects]
    # Stop precisely when the longest record ends. On fault show one frame
    # identifying the terminal condition if it falls between camera samples.
    frames = max(max(len(p.pos), 1+(p.a['k']+3)//4 if str(p.a['fault']) else 0) for p in panels)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix('.partial.mp4')
    cmd = ['ffmpeg', '-loglevel', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s',
           f'{width}x{height}', '-r', str(base.FPS), '-i', '-', '-an', '-vcodec', 'libx264',
           '-preset', 'veryfast', '-crf', '17', '-threads', '2', '-pix_fmt', 'yuv420p',
           '-movflags', '+faststart', str(tmp)]
    try:
        with subprocess.Popen(cmd, stdin=subprocess.PIPE) as enc:
            for frame in range(frames):
                views = [panel.paint(gl, objects, frame) for panel in panels]
                enc.stdin.write(np.hstack(views).tobytes())
            enc.stdin.close()
            if enc.wait():
                raise RuntimeError('ffmpeg failed')
        probe = subprocess.check_output(['ffprobe', '-v', 'error', '-select_streams', 'v:0', '-count_frames',
                    '-show_entries', 'stream=width,height,r_frame_rate,nb_read_frames', '-of', 'json', str(tmp)])
        stream = json.loads(probe)['streams'][0]
        if (stream['r_frame_rate'] != '25/1' or int(stream['nb_read_frames']) != frames
                or stream['width'] != width or stream['height'] != height):
            raise ValueError(stream)
        tmp.replace(out)
    finally:
        tmp.unlink(missing_ok=True)
    write(out.with_suffix('.csv'), [panel.summary for panel in panels])
    print(out, stream)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('paths', type=Path, nargs='+')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    render(args.paths, args.out)
