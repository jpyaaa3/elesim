"""Batch D100 command FK and quasi-static contact features. SI input, mm inside."""
import ctypes
from functools import lru_cache
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parent
URDF = Path('payload/data/models/assemblies/zed-mini/robot.physics.urdf')
LINKS = [f'node{i}' for i in range(10)]+['gripper_base','gripper_claw_left','gripper_claw_right',
                                       'camera','plate','housing','wedge']
FEATURES = ('first tick nx ny vn plate camera initial sweep foot hip displacement '
            'pinch support escape slip travel yaw closing early').split()


@lru_cache
def geometry():
    tree = ET.parse(URDF)
    offsets = [0]
    points = []
    for name in LINKS:
        col = tree.find(f"link[@name='{name}']/collision")
        path = URDF.parent / col.find('geometry/mesh').get('filename')
        vertices = np.array([s.split()[1:4] for s in path.read_text().splitlines()
                             if s.startswith('v ')], float)*1000
        assert col.find('origin').get('xyz') == '0 0 0'
        vertices = vertices[ConvexHull(vertices).vertices]
        points.append(vertices)
        offsets.append(offsets[-1]+len(vertices))
    return points, np.array(offsets, np.int32)


def frames(commands, *, arc=False):
    """Assembly transforms relative to neutral node0, matching D100 physics URDF."""
    linear, roll, a, b = commands.T
    rx = Rotation.from_euler('x', roll).as_matrix()
    ident = np.broadcast_to(np.eye(3),rx.shape)
    base = np.zeros_like(rx[:,:,0])
    base[:,0] = -41.
    slider = base.copy()
    slider[:,0] += linear*1000
    origin = slider + 41*rx[:,:,0]
    chain = []
    angle = np.zeros_like(a)
    for i in range(10):
        q = a if i<5 else b
        angle += q
        # Arc ablation uses exact circular-arc endpoints and midpoint tangent.
        direction = rx @ Rotation.from_euler('y',angle-q/2 if arc else angle).as_matrix()
        chain.append((origin,direction))
        step = 50*np.sinc(q/(2*np.pi)) if arc else np.full_like(q,50.)
        origin = origin + step[:,None]*direction[:,:,0]
    grip = origin-12*direction[:,:,1]
    g = direction @ Rotation.from_euler('y',-np.pi/2).as_matrix()
    chain.append((grip,g))
    for side in [-1,1]:
        chain.append((grip+g @ np.array([10.46,side*25.87,-19.]),
                      g @ Rotation.from_euler('x',np.pi/2).as_matrix()))
    chain.append((grip+g @ np.array([-42.062,-6.32,-5.021]),
                  g @ Rotation.from_euler('xyz',[-np.pi/2,0,np.pi/2]).as_matrix()))
    return chain+[(base-[0.,0.,103.],ident),(slider-[0.,0.,103.],ident),(slider,rx)]


def project(commands, *, arc=False, lag=True, stride=3):
    # Backward Euler, overdamped, with Kv/Kp = 0.1 s for both drive types.
    from scipy.signal import lfilter
    q = commands[:901]
    if lag:
        q = q[0]+lfilter([1/11],[1,-10/11],q-q[0],axis=0)
    q = q[::stride]
    meshes, boundaries = geometry()
    xyz = np.empty((len(q), boundaries[-1], 2))
    # Initial body pitch from the settled Stand recording. Solver points lie at z=0.
    projection = np.array([[1.,0.,.007244],[0.,1.,-.000095]])
    for (p,r),v,start,end in zip(frames(q,arc=arc),meshes,boundaries,boundaries[1:]):
        xyz[:,start:end] = (projection @ r @ v.T).transpose(0,2,1)+(p@projection.T)[:,None]
    return xyz,boundaries,q


@lru_cache
def backend(path):
    lib = ctypes.CDLL(str(Path(path).resolve()))
    ptr = np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS')
    lib.solve.argtypes = [ctypes.c_int]*5+[ptr,np.ctypeslib.ndpointer(dtype=np.int32),ptr,ptr,ptr]
    lib.solve.restype = None
    return lib


def features(lib, commands, xy, *, arc=False, stride=3, lag=True, rigid=False):
    commands = np.asarray(commands, dtype=np.float64)
    xy = np.asarray(xy, dtype=np.float64)
    if (commands.ndim != 2 or commands.shape[1] != 4 or not len(commands)
            or xy.ndim != 2 or xy.shape[1] != 2 or not len(xy)
            or not np.isfinite(commands).all() or not np.isfinite(xy).all()
            or not isinstance(stride, int) or stride < 1):
        raise ValueError("Expected finite [ticks,4] commands, [lanes,2] centers and a positive stride")
    vertices, boundaries, q = project(commands,arc=arc,stride=stride,lag=lag)
    # Local +X forward, +Y left.
    centers = np.ascontiguousarray(np.column_stack((xy[:,1]-144.5,-xy[:,0])),dtype=float)
    out = np.full((len(xy),len(FEATURES)),np.nan)
    backend(lib).solve(len(xy),len(q),stride,len(FEATURES),int(rigid),vertices,boundaries,
                       np.ascontiguousarray(q),centers,out)
    if not np.isfinite(out).all():
        raise ValueError('nonfinite contact features')
    return out
