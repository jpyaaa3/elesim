"""Sim-only diameter layers. A fan always selects its own measured command."""
import hashlib
import io
import json

import numpy as np
from elesim_protocol.hug_linear import TRAVEL_BUDGET_M

from .capture import CaptureTable

MANIFEST_SHA256 = '43943faada5a2e0b7fee0388ab8927d06fffaacaa1ab59b620a03e08b7113105'


def policy_diameter(mm):
    # Known Sim catalogue spacing is 5 mm. Never resolve an ambiguous midpoint.
    if not np.isfinite(mm) or not 50-1e-8 <= mm <= 200+1e-8:
        return None
    d = 5 * round(float(mm)/5)
    return d if abs(mm-d) <= 2+1e-8 else None


def checked_bytes(path, expected):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError('Wide hug checksum mismatch')
    return data


class WideCapture(CaptureTable):
    def __init__(self, model, diameter):
        root = model.root.parent/'hug-wide'
        hashes = json.loads(checked_bytes(root/'manifest.json', MANIFEST_SHA256))
        data = checked_bytes(root/f'd{diameter}.npz', hashes[str(diameter)])
        with np.load(io.BytesIO(data), allow_pickle=False) as z:
            rows = json.loads(z['rows'].item())
            paths = z['commands']
            if (z['diameter_mm'].item() != diameter or z['profile'].item() != model.profile_hash
                    or [r['point'] for r in rows] != [1,9,21,45]):
                raise ValueError('Wrong diameter or physics reference')
        m = model.meta
        if (paths.shape != (4,2001,4) or not np.isfinite(paths).all()
                or not np.allclose(paths[:,0],m['home'],rtol=0,atol=1e-7)
                or np.any(paths < np.asarray(m['lower'])-1e-7)
                or np.any(paths > np.asarray(m['upper'])+1e-7)
                or np.any(abs(np.diff(paths,axis=1)) > np.asarray(m["max_step"])+1e-7)
                or np.any(abs(np.diff(paths[:,:,0],axis=1)).sum(1)>TRAVEL_BUDGET_M+1e-9)):
            raise ValueError('Invalid wide hug command or motion limit')
        self.paths = {}
        for row,path in zip(rows, paths, strict=True):
            if (row['diameter_mm'] != diameter or
                    hashlib.sha256(path.astype('<f8',copy=False).tobytes()).hexdigest() != row['commands_sha256']):
                raise ValueError('Wide hug path binding mismatch')
            self.paths[row['point']] = path
        self.rows = rows
        self.centers = np.asarray([r['xy_mm'] for r in rows])
        radii = np.asarray([r['radii_mm'] for r in rows])
        if radii.shape != (4,8) or not np.isin(radii,[0,1,2,5,10,20]).all():
            raise ValueError('Invalid diameter tolerance table')
        self._build_fans(radii)

    def centers_for(self, allowance_mm):
        # A nominal centre may be near a notch. Test shifted parking goals
        # inside the same fan, keeping the original command and object pose.
        goals = super().centers_for(allowance_mm)
        offsets = np.mgrid[-16:17:2,-16:17:2].reshape(2,-1).T
        for i,ref in enumerate(self.rows):
            if self.center_clearance[i] >= allowance_mm:
                continue
            v = self.vertices[i]
            edges = self.edges[i]
            delta = offsets[:,None,:]-v
            t = np.sum(delta*edges,axis=2)/np.where(self.length2[i]>0,self.length2[i],1.)
            gap = np.linalg.norm(delta-np.clip(t,0,1)[:,:,None]*edges,axis=2).min(1)
            for j in np.argsort(-gap):
                if gap[j] < allowance_mm:
                    break
                xy = self.centers[i]+offsets[j]
                match = self.select(xy,allowance_mm)
                if match and match['point']==ref['point']:
                    goals.append(dict(ref,xy_mm=xy.tolist()))
                    break
        return goals

    def commands(self, row):
        ref = next(r for r in self.rows if r['point']==row['point'])
        if any(row[k]!=ref[k] for k in ('commands_sha256','xy_mm','q_deg','diameter_mm')):
            raise ValueError('Changed wide hug reference')
        return self.paths[row['point']].copy()
