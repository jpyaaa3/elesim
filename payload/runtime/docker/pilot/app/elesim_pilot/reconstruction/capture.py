"""Inverse lookup of D100 commands on measured, direction-dependent XY fans."""
import numpy as np


class CaptureTable:
    def __init__(self, rows, meta):
        self.rows = rows
        self.centers = np.asarray([r['xy_mm'] for r in rows], float)
        radii = np.asarray([r['radii_mm'] for r in rows], float)
        weights = np.asarray([r['weights'] for r in rows], float)
        anchors = np.asarray([a['q_deg'] for a in meta['anchors']])
        if (not rows or meta['diameter_mm'] != 100 or self.centers.shape != (len(rows), 2)
                or not np.isfinite(self.centers).all() or radii.shape != (len(rows), 16)
                or not np.isin(radii, [0, 2, 5, 10, 15, 20, 30]).all()
                or weights.shape != (len(rows), 3) or not (weights >= 0).all()
                or not np.allclose(weights.sum(axis=1), 1, rtol=0, atol=1e-12)
                or not np.allclose(weights @ anchors, [r['q_deg'] for r in rows], rtol=0, atol=1e-7)
                or any(not 0 <= r['mu_min'] <= meta['mu_max'] for r in rows)):
            raise ValueError('Invalid D100 capture table')
        self._build_fans(radii)

    def _build_fans(self, radii):
        self._point_index = {row['point']: i for i, row in enumerate(self.rows)}
        if len(self._point_index) != len(self.rows):
            raise ValueError('Ambiguous capture point')
        self.count = radii.shape[1]
        theta = np.arange(self.count)*2*np.pi/self.count
        self.vertices = radii[:, :, None]*np.column_stack((np.cos(theta), np.sin(theta)))
        self.edges = np.roll(self.vertices, -1, axis=1)-self.vertices
        self.length2 = np.sum(self.edges**2, axis=2)
        self.center_clearance = self._distance(-self.vertices)

    def _distance(self, delta, rows=slice(None)):
        # Distance to ALL segments, including notches on either side of a query.
        edges, length2 = self.edges[rows], self.length2[rows]
        t = np.sum(delta*edges, axis=2)/np.where(length2 > 0, length2, 1)
        nearest = delta-np.clip(t, 0, 1)[:, :, None]*edges
        return np.sqrt(np.min(np.sum(nearest**2, axis=2), axis=1))

    def centers_for(self, allowance_mm):
        return [r for r, clearance in zip(self.rows, self.center_clearance) if clearance >= allowance_mm]

    def select(self, xy, allowance_mm, *, planned_point=None):
        xy = np.asarray(xy, float)
        if xy.shape != (2,) or not np.isfinite(xy).all() or not 0 <= allowance_mm < np.inf:
            raise ValueError('Invalid capture query')
        # Revalidate the command already certified, independently of competing fans.
        first, rows = 0, slice(None)
        if planned_point is not None:
            if planned_point not in self._point_index:
                return None
            first = self._point_index[planned_point]
            rows = slice(first, first + 1)
        d = xy-self.centers[rows]
        sector = np.floor(np.arctan2(d[:, 1], d[:, 0])*self.count/(2*np.pi)).astype(int) % self.count
        idx = first + np.arange(len(d)), sector
        edge = self.edges[idx]
        p = d-self.vertices[idx]
        inside = edge[:, 0]*p[:, 1]-edge[:, 1]*p[:, 0] >= -1e-9
        margin = self._distance(d[:, None, :]-self.vertices[rows], rows)-allowance_mm
        area = self.vertices[idx][:, 0]*edge[:, 1]-self.vertices[idx][:, 1]*edge[:, 0]
        valid = inside & (area > 1e-9) & (margin >= 0)
        if not valid.any():
            return None
        i = int(np.argmax(np.where(valid, margin, -np.inf)))
        return dict(self.rows[first+i], measured_xy_mm=xy.tolist(), capture_margin_mm=float(margin[i]),
                    capture_allowance_mm=float(allowance_mm))
