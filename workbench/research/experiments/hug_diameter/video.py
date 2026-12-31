"""Render two synchronized views of a solved diameter replay at physical speed.

The overview is fixed in world space. The detail view follows the measured
arm carriage and roll. No kinematic reconstruction or time interpolation.
Use the local CPU, Mesa EGL, OpenCV and ffmpeg with libx264.
"""
import argparse
import ctypes as ct
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import subprocess

import numpy as np
from scipy.spatial.transform import Rotation


URDF = Path('payload/data/models/assemblies/zed-mini/robot.physics.urdf')
WIDTH, HEIGHT, SPLIT = 1280, 720, 748
TOP, IMAGE_H = 64, 556
SCALE = 2


@dataclass
class Replay:
    lane: int
    links: list[str]
    ticks: np.ndarray
    dt: float
    diameter: float
    transforms: np.ndarray
    clearance: np.ndarray
    hold: np.ndarray
    touch: np.ndarray
    result: dict
    free: bool

    @classmethod
    def load(cls, trace, report, lane, urdf=URDF):
        info = json.loads(report.read_text())
        if (info['schema'] != 'hug-diameter-replay-v1' or info['height_m'] != 1.1
                or info['urdf_sha256'] != hashlib.sha256(urdf.read_bytes()).hexdigest()):
            raise ValueError('Replay needs its matching assembly and cylinder profile')
        with np.load(trace, allow_pickle=False) as src:
            valid = src['valid']
            if (valid.ndim != 2 or not 0 <= lane < len(valid) or len(info['rows']) != len(valid)
                    or src['diameter_mm'].item() != info['diameter_mm'] or src['dt_s'].item() != info['dt_s']):
                raise ValueError('Inconsistent replay metadata or lane')
            row = info['rows'][lane]
            dt = info['dt_s']
            ticks = src['ticks']
            if (row['index'] != lane or not np.array_equal(ticks, np.arange(0, 4*len(ticks), 4))
                    or not np.array_equal(valid[lane], ticks <= row['tick'])
                    or not np.array_equal(ticks[valid[lane]], np.arange(0, row['tick']+1, 4))):
                raise ValueError('Invalid or mismatched terminal tick')
            links = src['links'].tolist()
            samples = int(valid[lane].sum())
            def data(name):
                # Copy the selected lane so the large compressed batch can be released.
                return src[name][lane, :samples].copy()

            robot, obj = data('poses'), data('object_pose')
            gap, hold, touch = data('clearance_m'), data('hold_s'), data('touch')
        if (robot.shape != (samples, len(links), 7) or obj.shape != (samples, 7)
                or gap.shape != (samples,) or hold.shape != gap.shape or touch.shape != (samples, 2)
                or len(set(links)) != len(links) or not np.isfinite(gap).all() or not np.isfinite(hold).all()):
            raise ValueError('Invalid pose or diagnostic stream')
        poses = np.concatenate((robot, obj[:, None]), axis=1)
        if not np.isfinite(poses).all() or not np.allclose(np.linalg.norm(poses[:, :, 3:], axis=2), 1., atol=1e-4):
            raise ValueError('Invalid solved poses')
        if row['tick'] % 4 == 0 and not np.allclose(obj[-1, :3], row['final_xyz_m'], atol=1e-6):
            raise ValueError('Terminal pose differs from the physical report')
        if (row['success'] != (row['reason'] == 'success')
                or (row['success'] and not np.isclose(hold[-1]+(row['tick'] % 4)*dt, row['hold_s']))):
            raise ValueError('Hold record differs from the physical report')
        transforms = np.tile(np.eye(4), (*poses.shape[:2], 1, 1))
        transforms[:, :, :3, 3] = poses[:, :, :3]
        rotations = Rotation.from_quat(poses[:, :, [4, 5, 6, 3]].reshape(-1, 4))
        transforms[:, :, :3, :3] = rotations.as_matrix().reshape(*poses.shape[:2], 3, 3)
        return cls(lane, links, ticks[:samples], dt, info['diameter_mm'], transforms, gap, hold,
                   touch.astype(bool), row, info['free'])


def _cylinder(gl, diameter):
    """The simulated shape is a solid cylinder with its local Z as axis."""
    radius = diameter/2000.
    ring = np.linspace(0, 2*np.pi, 97)
    xy = list(zip(np.cos(ring), np.sin(ring)))
    gl.glNormal3f.argtypes = [ct.c_float]*3
    ident = gl.glGenLists(1)
    gl.glNewList(ident, 0x1300)
    gl.glBegin(8)  # quad strip
    for x, y in xy:
        gl.glNormal3f(x, y, 0.)
        for z in (.55, -.55):
            gl.glVertex3f(radius*x, radius*y, z)
    gl.glEnd()
    for sign in (1, -1):
        gl.glBegin(6)  # triangle fan
        gl.glNormal3f(0., 0., sign)
        gl.glVertex3f(0., 0., sign*.55)
        for x, y in xy[::sign]:
            gl.glVertex3f(radius*x, radius*y, sign*.55)
        gl.glEnd()
    gl.glEndList()
    return ident


def _view(eye, centre, up):
    back = np.asarray(eye, float)
    back /= np.linalg.norm(back)
    right = np.cross(up, back)
    right /= np.linalg.norm(right)
    frame = np.eye(4)
    frame[:3, :3] = [right, np.cross(back, right), back]
    frame[:3, 3] = -frame[:3, :3]@centre - [0., 0., 3.]
    return frame


def overview(replay):
    """Fit the whole trajectory once, including both ends and the floor."""
    frame = _view([.42, -1., .32], np.zeros(3), [0., 0., 1.])
    obj = replay.transforms[:, -1]
    axis = obj[:, :3, 2]*.55
    points = np.vstack((replay.transforms[:, :-1, :3, 3].reshape(-1, 3),
                        obj[:, :3, 3]+axis, obj[:, :3, 3]-axis))
    projected = points @ frame[:2, :3].T
    lo, hi = projected.min(0), projected.max(0)
    frame[:2, 3] -= (lo+hi)/2
    padding = max(.12, replay.diameter/2000+.055)
    span = (hi-lo+2*padding) * [IMAGE_H/SPLIT, 1.]
    return frame, span.max()


def _floor(gl):
    gl.glDisable(0x0B50)
    gl.glColor3f(.886, .904, .918)
    gl.glBegin(7)
    for x, y in [(-5, -5), (5, -5), (5, 5), (-5, 5)]:
        gl.glVertex3f(x, y, 0.)
    gl.glEnd()
    gl.glColor3f(.8, .83, .85)
    gl.glBegin(1)
    for i in range(-20, 21):
        u = i/4
        for x, y in [(u, -5), (u, 5), (-5, u), (5, u)]:
            gl.glVertex3f(x, y, .001)
    gl.glEnd()


def _draw(gl, mesh, objects, offset, width, view, height, transforms, shadow):
    gl.glViewport(SCALE*offset, 0, SCALE*width, SCALE*IMAGE_H)
    gl.glMatrixMode(0x1701)
    gl.glLoadIdentity()
    w = height*width/IMAGE_H
    gl.glOrtho(-w/2, w/2, -height/2, height/2, .01, 30.)
    gl.glMatrixMode(0x1700)
    mesh.matrix(gl, 'glLoadMatrixd', view)
    if shadow:
        _floor(gl)
        projected = np.eye(4)
        projected[:3, 2] = [-.26, .32, 0.]
        projected[2, 3] = .002
        gl.glColor3f(.71, .75, .77)
        for idx, ident, origin, _ in objects:
            mesh.matrix(gl, 'glLoadMatrixd', view@projected@transforms[idx]@origin)
            gl.glCallList(ident)

    gl.glLoadIdentity()
    gl.glLightfv(0x4000, 0x1203, (ct.c_float*4)(.45, .65, 1., 0.))
    gl.glLightfv(0x4000, 0x1200, (ct.c_float*4)(.20, .20, .20, 1.))
    gl.glLightfv(0x4000, 0x1201, (ct.c_float*4)(.65, .65, .65, 1.))
    gl.glEnable(0x0B50)
    gl.glEnable(0x4000)
    gl.glEnable(0x0B57)
    for idx, ident, origin, shade in objects:
        mesh.matrix(gl, 'glLoadMatrixd', view@transforms[idx]@origin)
        gl.glColor3f(*shade)
        gl.glCallList(ident)


class Renderer:
    def __init__(self, replay, urdf=URDF):
        os.environ.update(LIBGL_ALWAYS_SOFTWARE='1', GALLIUM_DRIVER='llvmpipe', EGL_PLATFORM='surfaceless')
        os.environ.setdefault('LP_NUM_THREADS', '4')
        from workbench.research.analysis import go2_loop_mesh_video as mesh
        self.mesh = mesh
        previous = mesh.W, mesh.H
        try:
            mesh.W, mesh.H = SCALE*WIDTH, SCALE*IMAGE_H
            self.gl = gl = mesh.gl_context()
        finally:
            mesh.W, mesh.H = previous
        gl.glGetString.restype = ct.c_char_p
        if b'llvmpipe' not in gl.glGetString(0x1F01):
            raise RuntimeError('CPU Mesa llvmpipe renderer required')
        gl.glOrtho.argtypes = [ct.c_double]*6
        gl.glClearColor(.93, .945, .956, 1.)
        self.replay = replay
        self.objects = []
        for idx, ident, origin, shade in mesh.geometry(gl, urdf, replay.links):
            name = replay.links[idx]
            if name.startswith('node'):
                shade = (.08, .47, .55) if int(name[4:]) < 5 else (.13, .31, .46)
            elif name.startswith('gripper'):
                shade = (.12, .22, .28)
            self.objects.append((idx, ident, origin, shade))
        self.objects.append((-1, _cylinder(gl, replay.diameter), np.eye(4), (.95, .49, .13)))
        self.world = overview(replay)
        self.wedge = replay.links.index('wedge')
        self.arm = [replay.links.index(name) for name in [*(f'node{i}' for i in range(10)), 'gripper_base']]
        self.pixels = np.empty((SCALE*IMAGE_H, SCALE*WIDTH, 3), np.uint8)

    def frame(self, i, label):
        import cv2

        gl, replay = self.gl, self.replay
        transforms = replay.transforms[i]
        gl.glClear(0x4100)
        _draw(gl, self.mesh, self.objects, 0, SPLIT, *self.world, transforms, True)
        centre = transforms[self.arm, :3, 3].mean(0)
        rotation = transforms[self.wedge, :3, :3]
        close = _view(rotation@[.045, -1., .06], centre, rotation[:, 2])
        _draw(gl, self.mesh, self.objects, SPLIT, WIDTH-SPLIT, close, .80, transforms, False)
        gl.glReadPixels(0, 0, SCALE*WIDTH, SCALE*IMAGE_H, 0x80E0, 0x1401, self.mesh.pointer(self.pixels))
        if gl.glGetError():
            raise RuntimeError('EGL render error')
        frame = np.full((HEIGHT, WIDTH, 3), (249, 249, 247), np.uint8)
        frame[TOP:TOP+IMAGE_H] = cv2.resize(self.pixels[::-1], (WIDTH, IMAGE_H), interpolation=cv2.INTER_AREA)
        frame[TOP:TOP+IMAGE_H, SPLIT-2:SPLIT+2] = 255
        annotate(frame, replay, i, label)
        return frame


def annotate(frame, replay, i, label):
    import cv2

    ink, muted = (53, 43, 26), (105, 94, 73)
    def text(value, x, y, size=.55, color=ink, weight=1):
        cv2.putText(frame, value, (x, y), cv2.FONT_HERSHEY_SIMPLEX, size, color, weight, cv2.LINE_AA)

    text(f'{replay.diameter:g} mm', 24, 40, .88, ink, 2)
    text(label, 175, 39, .68)
    text(('Free base' if replay.free else 'Fixed base')+f'   /   lane {replay.lane}', 985, 39, .61, muted)
    text('World view', 22, TOP+32, .56, muted)
    cv2.rectangle(frame, (SPLIT+12, TOP+8), (SPLIT+263, TOP+44), (245, 241, 237), -1)
    text('Arm view   /   follows roll', SPLIT+22, TOP+32, .56, muted)
    clearance = round(float(replay.clearance[i])*1000, 1) or 0.
    for x, name, value in [(24, 'Simulation time', f'{(replay.ticks[i]+1)*replay.dt:.2f} s'),
                           (235, 'Floor clearance', f'{clearance:.1f} mm'),
                           (485, 'Hold window', f'{replay.hold[i]:.2f} s')]:
        text(name, x, 654, .53, muted)
        text(value, x, 693, .88, ink, 2)
    for j, name in enumerate(('Segment 1', 'Segment 2')):
        y = 656+33*j
        color = [(128, 125, 16), (119, 73, 26)][j] if replay.touch[i, j] else (203, 201, 197)
        cv2.circle(frame, (717, y-6), 7, color, -1, cv2.LINE_AA)
        text(name+' contact', 736, y, .49)
    row = replay.result
    cv2.line(frame, (933, 642), (933, 698), (207, 205, 203))
    text(f"Result at {row['duration_s']:.2f} s", 960, 654, .53, muted)
    result = f"Held {row['hold_s']:.2f} s" if row['success'] else row['reason'].replace('_', ' ').capitalize()
    text(result, 960, 693, .78, (114, 103, 14) if row['success'] else (42, 73, 166), 2)


def render(trace, output, lane, report, *, label='Cylinder wrap', urdf=URDF):
    import cv2

    cv2.setNumThreads(1)
    if output.exists() or output.suffix.lower() != '.mp4':
        raise ValueError('Choose a fresh MP4 output')
    if not label.isascii() or not label.isprintable() or len(label) > 54:
        raise ValueError('Use a short ASCII display label')
    replay = Replay.load(trace, report, lane, urdf)
    renderer = Renderer(replay, urdf)
    output.parent.mkdir(exist_ok=True, parents=True)
    command = ['ffmpeg', '-v', 'error', '-n', '-f', 'rawvideo', '-pix_fmt', 'bgr24',
               '-s', f'{WIDTH}x{HEIGHT}', '-r', str(1/(4*replay.dt)), '-i', '-', '-c:v', 'libx264',
               '-threads', '3', '-preset', 'veryfast', '-crf', '17', '-pix_fmt', 'yuv420p',
               '-movflags', '+faststart', str(output)]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
        for i in range(len(replay.ticks)):
            encoder.stdin.write(renderer.frame(i, label).tobytes())
        encoder.stdin.close()
        if encoder.wait():
            raise RuntimeError('ffmpeg encoding failed')
    print(output, len(replay.ticks), 'frames')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('trace', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--report', type=Path, required=True)
    parser.add_argument('--lane', type=int, required=True)
    parser.add_argument('--urdf', type=Path, default=URDF)
    parser.add_argument('--label', default='Cylinder wrap')
    render(**vars(parser.parse_args()))
