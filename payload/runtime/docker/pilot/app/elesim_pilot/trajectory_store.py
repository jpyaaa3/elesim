"""Pilot-local successful-path artifacts; no leases, credentials or motion I/O."""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import heapq
import json
import os
from pathlib import Path
import stat
import uuid

import numpy as np

JOINTS = ['linear_m', 'roll_rad', 'theta1_rad', 'theta2_rad']
MAX_BYTES = 2 * 1024 * 1024


def _encoded(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def checked_record(raw):
    fields = {'schema_version','joint_order','frame','completion','name','created_at',
              'positions','dt_s','target_local_xyz','digests','mapping','sha256'}
    if not isinstance(raw,dict) or set(raw) != fields:
        raise ValueError('invalid saved trajectory fields')
    checksum = raw['sha256']
    if checksum != hashlib.sha256(_encoded({k:v for k,v in raw.items() if k!='sha256'})).hexdigest():
        raise ValueError('saved trajectory checksum mismatch')
    if (type(raw['schema_version']) is not int or raw['schema_version'] != 1
            or raw['joint_order'] != JOINTS or raw['frame'] != 'arm_base'
            or raw['completion'] != 'measured_goal_reached'):
        raise ValueError('unsupported saved trajectory format')
    def numeric_row(row, size):
        return (isinstance(row, list) and len(row) == size
                and all(type(value) in (float, int) for value in row))

    if (not isinstance(raw["positions"], list) or not 2 <= len(raw["positions"]) <= 5000
            or not all(numeric_row(row, 4) for row in raw["positions"])
            or not numeric_row(raw["target_local_xyz"], 3)):
        raise ValueError("invalid saved trajectory vectors")
    q = np.asarray(raw["positions"], dtype=float)
    if type(raw['dt_s']) not in (int,float):
        raise ValueError('invalid saved trajectory timing')
    dt = float(raw['dt_s'])
    xyz = np.asarray(raw['target_local_xyz'],dtype=float)
    if (q.ndim != 2 or q.shape[1] != 4 or not 2 <= len(q) <= 5000
            or not np.isfinite(q).all() or not np.isfinite(dt) or not 0 < dt <= .1
            or (len(q)-1)*dt > 120 or xyz.shape != (3,) or not np.isfinite(xyz).all()):
        raise ValueError('invalid saved trajectory samples/timing/target')
    if (not isinstance(raw['digests'],list) or len(raw['digests']) != 4
            or any(not isinstance(v,str) or len(v)!=64 or any(c not in '0123456789abcdef' for c in v)
                   for v in raw['digests']) or not isinstance(raw['mapping'],dict)):
        raise ValueError('invalid saved model/world/mapping identity')
    name = raw['name']
    if (not isinstance(name,str) or not 1 <= len(name.strip()) <= 64
            or not name.isprintable()):
        raise ValueError('trajectory name must contain 1..64 printable characters')
    if not isinstance(raw['created_at'],str) or len(raw['created_at']) > 40:
        raise ValueError('invalid saved trajectory timestamp')
    return raw


class TrajectoryStore:
    def __init__(self, directory):
        self.directory = Path(directory).expanduser().absolute()
        self._items = []
        self.error = ''
        # Read once at startup. Status polling and motion ticks never scan disk.
        try:
            self._check_root()
            if self.directory.exists():
                files = heapq.nlargest(128, self.directory.glob("*.json"), key=lambda p: p.lstat().st_mtime)
                for path in files:
                    try:
                        raw = self.load(path.stem)
                        self._items.append(self._summary(path.stem,raw))
                    except (OSError,ValueError,OverflowError,RecursionError):
                        self.error = 'Some saved trajectory files could not be read.'
        except (OSError,ValueError,OverflowError,RecursionError) as exc:
            self.error = str(exc)

    def _check_root(self):
        for path in (self.directory,*self.directory.parents):
            if path.is_symlink():
                raise ValueError('saved trajectory directory must not contain symlinks')

    @staticmethod
    def _summary(identifier, raw):
        return {'id':identifier,'name':raw['name'],'created_at':raw['created_at'],
                'waypoints':len(raw['positions']),'duration_s':(len(raw['positions'])-1)*raw['dt_s']}

    def catalog(self):
        return [dict(v) for v in self._items]

    def load(self, identifier):
        if (not isinstance(identifier,str) or len(identifier)!=32
                or any(c not in '0123456789abcdef' for c in identifier)):
            raise ValueError('invalid saved trajectory ID')
        self._check_root()
        descriptor = os.open(self.directory/(identifier+'.json'),os.O_RDONLY|os.O_NONBLOCK|getattr(os,'O_NOFOLLOW',0))
        with os.fdopen(descriptor,'rb') as stream:
            info = os.fstat(stream.fileno())
            if not stat.S_ISREG(info.st_mode) or info.st_size > MAX_BYTES:
                raise ValueError('saved trajectory is not a bounded regular file')
            data = stream.read(MAX_BYTES+1)
        if len(data)>MAX_BYTES:
            raise ValueError('saved trajectory exceeds size limit')
        try:
            return checked_record(json.loads(data))
        except (TypeError, OverflowError, RecursionError) as exc:
            raise ValueError('invalid saved trajectory data') from exc

    def save(self, name, completed):
        if not isinstance(name,str):
            raise ValueError('trajectory name must be text')
        raw = {**completed,'name':name.strip(),
               'schema_version':1,'joint_order':JOINTS,'frame':'arm_base',
               'completion':'measured_goal_reached',
               'created_at':datetime.now(timezone.utc).isoformat()}
        raw['sha256'] = hashlib.sha256(_encoded(raw)).hexdigest()
        checked_record(raw)
        data = _encoded(raw)
        if len(data)>MAX_BYTES:
            raise ValueError('saved trajectory exceeds size limit')
        self._check_root()
        self.directory.mkdir(parents=True,exist_ok=True,mode=0o700)
        identifier = uuid.uuid4().hex
        path = self.directory/(identifier+'.json')
        temporary = self.directory/(identifier+'.tmp')
        try:
            with temporary.open('xb') as out:
                os.chmod(temporary,0o600)
                out.write(data)
                out.flush()
                os.fsync(out.fileno())
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)
        item = self._summary(identifier,raw)
        self._items = [item,*self._items][:128]
        self.error = ''
        return dict(item)


def validate_replay(planner, saved, start, local):
    """Run on the planner worker. A return is a distinct, single-use plan."""
    points = np.asarray(saved["positions"], dtype=float)
    dt = float(saved["dt_s"])
    bounds = np.asarray(planner.bounds)
    limits = np.asarray(planner.metadata["max_velocity"], dtype=float)
    if limits.shape != (4,) or not np.isfinite(limits).all() or np.any(limits <= 0):
        raise ValueError("invalid current velocity limits")

    def validate(path, step):
        if (not .01 <= step <= .1 or path.ndim != 2 or path.shape[1] != 4
                or not 2 <= len(path) <= 5000 or (len(path)-1)*step > 120
                or not np.isfinite(path).all() or np.any(path < bounds[:, 0])
                or np.any(path > bounds[:, 1])):
            raise ValueError("path exceeds current timing or joint bounds")
        if np.any(np.abs(np.diff(path, axis=0))/step > limits*1.05 + 1e-5):
            raise ValueError("path exceeds current velocity limits")
        stride = int(np.ceil(step/.025))
        dense = np.linspace(path[:-1], path[1:], stride, endpoint=False, axis=1)
        dense = np.vstack((dense.reshape(-1, 4), path[-1]))
        if len(dense) > 5000:
            raise ValueError("resampled path exceeds 5000 waypoints")
        planner.validate_path(dense, target_sphere_center=local)
        return dense, step/stride

    path, step = validate(points, dt)
    end = np.asarray(planner.forward(points[-1])["position"])
    if not np.isfinite(end).all() or np.linalg.norm(end-local) > .001:
        raise ValueError("saved endpoint no longer matches target")
    returning = bool(np.any(np.abs(start-points[0]) > [0.001, .015, .015, .015]))
    if returning:
        approach = planner.plan_joint(start, points[0], target_sphere_center=local)
        path, step = validate(np.asarray(approach.positions), float(approach.dt_s))
        if (not np.allclose(path[0], start, atol=1e-4, rtol=0)
                or not np.allclose(path[-1], points[0], atol=1e-4, rtol=0)):
            raise ValueError("return path endpoints differ from measured and saved starts")
    else:
        planner.validate_path(np.linspace(start, points[0], 5), target_sphere_center=local)
    return dict(positions=path, dt=step, returning=returning,
                fk=[planner.forward(q)["position"] for q in (start, path[-1], points[-1])])
