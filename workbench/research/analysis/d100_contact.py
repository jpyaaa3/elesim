"""Resolve D100 center travel, cylinder spin and material slip on the solved contact pairs."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


def dot(a, b):
    return np.einsum('...i,...i->...', a, b)


def apply(r, x):
    return np.einsum('...ij,...j->...i', r, x)


def transpose(r):
    return np.swapaxes(r, -1, -2)


def material_delta(before, after, r0, r1, x):
    """Move the material point at world position x through one rigid step."""
    return after + apply(r1, apply(transpose(r0), x - before)) - x


def relative_motion(obj, link, normal, axis):
    """Cylinder displacement relative to support at their common contact point."""
    delta = obj - link
    tangent = delta - dot(delta, normal)[:, None] * normal
    around = np.cross(normal, axis)
    length = np.linalg.norm(around, axis=1)
    if np.any(length < .9):
        raise ValueError('Expected radial contacts on the cylindrical wall')
    around /= length[:, None]
    axial = np.cross(around, normal)
    return tangent, dot(tangent, around), dot(tangent, axial)


def unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def spin_tilt(initial, final):
    # Swing-twist decomposition about the initial cylinder z axis.
    rot = Rotation.from_matrix(initial.T @ final)
    _, _, z, w = rot.as_quat(canonical=True)
    return 2*np.arctan2(z, w), np.arccos(np.clip(rot.as_matrix()[2, 2], -1, 1))


def squeeze_step(tick, n, fn, arm, count):
    """Fit n_x dx + n_z dz = n · d_support for a near-horizontal cylinder.

    Uses the measured normals and surface motion, not the observed center
    displacement. No spin term is needed for a circular section. Weight by
    normal load and reject underdetermined fits.
    """
    x, z = n[:, 0], n[:, 2]
    rhs = dot(n, arm)
    def weighted(v):
        return np.bincount(tick, weights=v*fn, minlength=count)
    xx, xz, zz = (weighted(v) for v in (x*x, x*z, z*z))
    u, v = weighted(x*rhs), weighted(z*rhs)
    det = xx*zz-xz*xz
    valid = det > 1e-6*(xx+zz)**2
    result = np.full((count, 2), np.nan)
    result[valid] = np.column_stack((u*zz-v*xz, v*xx-u*xz))[valid]/det[valid,None]
    return result


class Diagnostic:
    def __init__(self, file, baseline):
        record = file.with_suffix('.json')
        if baseline is not None and record.read_bytes() != (baseline / record.name).read_bytes():
            raise ValueError(f'Changed replay trace in {file.stem}')
        data = json.loads(record.read_text())
        trace = data['trace']
        self.summary = data['summary']
        self.tag = file.stem
        with np.load(file, allow_pickle=False) as z:
            d = dict(z)
        self.dt = float(d['dt'])
        self.names = list(d['names'])
        frames = d['frames']
        self.p = frames[:, :, :3].copy()
        self.r = Rotation.from_quat(frames[:, :, [4,5,6,3]].reshape(-1, 4)).as_matrix().reshape(
            *frames.shape[:2], 3, 3)
        self.time = np.arange(len(frames))*self.dt
        self.q = np.array([s['q'] for s in trace])
        self.hold = np.array([s['hold_s'] for s in trace])
        self.target = np.array([s['target'] for s in trace])
        self.last = int(np.flatnonzero(np.diff(self.target, axis=0).any(axis=1))[-1]+1)
        self.first = int(np.flatnonzero(self.hold > 0)[0])
        assert len(trace) == len(frames) and np.all(self.hold[self.first:] > 0)
        assert np.array_equal(self.p[:, -1], [s['object_m'] for s in trace])
        self.g = self.names.index('gripper_base')
        bt = transpose(self.r[:, self.g])
        self.center = apply(bt, self.p[:, -1]-self.p[:, self.g])
        self.orient = bt @ self.r[:, -1]
        self.reset = np.flatnonzero((self.hold[:-1] > 0) & (self.hold[1:] == self.dt))+1
        # Recreate the actual reset crossing before the evaluator clears its accumulator.
        self.shift = np.zeros(len(trace))
        self.events = []
        for start, end in zip([self.first, *self.reset], [*self.reset, len(trace)]):
            shift = np.linalg.norm(self.center[start:end]-self.center[start].astype('f'), axis=1)
            self.shift[start:end] = shift*1000
            np.testing.assert_allclose(np.maximum.accumulate(shift),
                                       [s['slip_m'] for s in trace[start:end]], atol=1e-7)
            if end != len(trace):
                crossed = np.linalg.norm(self.center[end]-self.center[start].astype('f'))*1000
                assert crossed > 10.
                self.events.append(dict(start_s=self.time[start], end_s=self.time[end],
                                        center_mm=crossed))
        self.contacts(d)

    def contacts(self, d):
        a, b = d['link_a'], d['link_b']
        left = np.isin(a, d['object_ids'])
        assert np.all(left ^ np.isin(b, d['object_ids']))
        other = np.where(left, b, a)
        keep = (d['tick'] >= self.first) & (np.linalg.norm(d['force_a'], axis=1) > 1e-4)
        index = dict(zip(d['indices'], range(len(self.names))))
        self.links = np.array([index[i] for i in other[keep]])
        t = self.t = d['tick'][keep]
        sign = np.where(left[keep], 1., -1.)[:, None]
        # Genesis gives the B-to-A normal and the force on A. Orient both onto the load.
        n = self.normal = unit(d['normal'][keep] * sign)
        force = self.force = d['force_a'][keep] * sign
        self.fn = dot(force, n)
        assert self.fn.min() >= -1e-5
        x = self.x = d['position'][keep].astype(float)
        # Collision geometry is evaluated before integration. Use each current
        # contact only once, with both bodies' poses bracketing that solve.
        def advance(i):
            return material_delta(self.p[t-1, i], self.p[t, i],
                                  self.r[t-1, i], self.r[t, i], x)
        obj, arm = advance(-1), advance(self.links)
        axis = self.r[t-1, -1, :, 2]
        tangent, around, axial = relative_motion(obj, arm, n, axis)
        self.surface = np.column_stack((np.linalg.norm(tangent, axis=1), around, axial))*1000
        self.support = self.aggregate(self.fn)
        self.net_z = self.aggregate(force[:, 2])
        self.fz = {self.names[i]: self.aggregate(force[:, 2], self.links == i)
                   for i in np.unique(self.links)}
        self.loads = {self.names[i]: self.aggregate(self.fn, self.links == i)
                      for i in np.unique(self.links)}
        self.proximal = np.isin(self.links, [self.names.index(f'node{i}') for i in range(5)])
        # Work on both sides of the contact. N m -> mJ. Subtracting the
        # base transport separates deformation of the arm from body motion.
        arm_local = arm - advance(self.names.index('base'))
        self.work = {key: self.aggregate(values)*1000 for key, values in dict(
            object_mJ=dot(force, obj), arm_mJ=dot(force, arm),
            object_normal_mJ=self.fn*dot(n, obj),
            normal_mJ=self.fn*dot(n, arm), base_mJ=dot(force, arm-arm_local),
            tangential_loss_mJ=-dot(force, tangent),
            normal_loss_mJ=-self.fn*dot(n, obj-arm)).items()}
        self.fit = squeeze_step(t, n, self.fn, arm, len(self.time))
        self.axis_deviation = np.degrees(np.arccos(np.clip(abs(self.r[:, -1, 1, 2]), 0, 1)))
        self.side = {}
        for name, mask in (('proximal', self.proximal), ('distal', ~self.proximal)):
            load = self.aggregate(self.fn, mask)
            assert np.all(load[self.first:] > .01)
            w = self.fn[mask]/load[t[mask]]
            self.side[name] = np.array([
                np.bincount(t[mask], weights=w*value[mask], minlength=len(self.time))
                for value in self.surface.T]).T
        # A sign error or missing support is visible against gravity at rest.
        assert abs(self.net_z[-400:].mean() - .3*9.81) < .03

    def aggregate(self, values, mask=slice(None)):
        return np.bincount(self.t[mask], weights=values[mask], minlength=len(self.time))

    def gap(self, start, end):
        # Mark the two opposing patches at the start and follow those same
        # material points on the links. Contact migration cannot shorten this gap.
        selected = self.t == start+1
        links = self.links[selected]
        patches = self.x[selected]
        moved = patches + material_delta(self.p[start, links], self.p[end, links],
                                        self.r[start, links], self.r[end, links], patches)
        side = self.proximal[selected]
        def distance(points):
            centers = [np.average(points[m], weights=self.fn[selected][m], axis=0)
                       for m in (side, ~side)]
            return np.linalg.norm(centers[0]-centers[1])
        return 1000*(distance(patches)-distance(moved))

    def window(self, start, end):
        sl = slice(start+1, end+1)
        pose = self.orient
        spin, tilt = spin_tilt(pose[start], pose[end])
        world_spin, world_tilt = spin_tilt(self.r[start, -1], self.r[end, -1])
        travel = (self.center[end]-self.center[start])*1000
        h = 1000*(self.p[end, -1, 2]-self.p[start, -1, 2])
        out = dict(start_s=self.time[start], end_s=self.time[end], rise_mm=h, gravity_mJ=h*.3*9.81,
                   world_spin_deg=np.degrees(world_spin), world_tilt_deg=np.degrees(world_tilt),
                   center_mm=np.linalg.norm(travel), center_axial_mm=travel @ pose[start, :, 2],
                   spin_deg=np.degrees(spin), spin_arc_mm=50*spin, tilt_deg=np.degrees(tilt),
                   closing_mm=self.gap(start, end), mean_vertical_N=self.net_z[sl].mean())
        for i in range(2):
            out[f'bend{i+1}_deg'] = np.degrees(self.q[end, 2+i]-self.q[start, 2+i])*5
        for side, values in self.side.items():
            for name, value in zip(('travel_mm', 'around_mm', 'axial_mm'), values[sl].sum(axis=0)):
                out[f'{side}_{name}'] = value
        out.update({k: v[sl].sum() for k, v in self.work.items()})
        out['object_tangent_mJ'] = out['object_mJ']-out['object_normal_mJ']
        return out

    def settled_window(self):
        a = self.last
        stats = self.window(a, len(self.time)-1)
        new_support = np.flatnonzero((self.time >= self.time[self.first]) & (self.loads['node3'] > 1.))
        first = int(new_support[0]) if len(new_support) else None
        stats['node3_first_N_s'] = self.time[first] if first is not None else None
        for name in ('node2', 'node3', 'gripper_base'):
            stats[name+'_z_N'] = self.fz[name][a+1:a+41].mean()
        # Restrict the two-contact estimate to the part before the third
        # support takes load. Don't extrapolate to the transfer or to lift.
        if first is not None and first > a+1:
            fit = self.fit[a+1:first]
            assert np.all(np.isfinite(fit)) and self.axis_deviation[a:first].max() < 1.
            pred = fit.sum(axis=0)*1000
            dx = (self.p[first-1, -1]-self.p[a, -1])*1000
            stats.update(fit_x_mm=pred[0], fit_z_mm=pred[1], actual_x_mm=dx[0], actual_z_mm=dx[2])
        return stats

    def panel(self):
        """XZ projection in mm, preserving all event times in the display subset."""
        a = self.last
        hits = np.flatnonzero((self.time >= self.time[self.first]) & (self.loads['node3'] > 1.))
        event = int(hits[0]) if len(hits) else None
        ticks = np.unique(np.r_[np.arange(a, len(self.time), 10), len(self.time)-1,
                               self.reset[self.reset >= a], hits[:1][hits[:1] >= a]])
        new_origin = self.p[a, -1]
        centers = 1000*(self.p[ticks, -1]-new_origin)
        total = {}
        for name, loads in self.loads.items():
            m = self.links == self.names.index(name)
            pos = (self.x-new_origin)*1000
            total[name] = np.array([
                *(self.aggregate(pos[:, i]*self.fn, m)/np.maximum(loads, 1e-9) for i in (0,2)),
                *(self.aggregate(self.force[:, i], m) for i in (0,2)), loads]).T
        proximal = self.side['proximal'][a+1:,0].cumsum()
        distal = self.side['distal'][a+1:,0].cumsum()
        series = np.stack((np.r_[0, proximal], np.r_[0, distal]), axis=1)
        rows = []
        for i, t in enumerate(ticks):
            spin, _ = spin_tilt(self.orient[a], self.orient[t])
            rows.append([self.time[t], *centers[i,[0,2]], self.gap(a, t),
                         np.degrees(spin), *series[t-a], self.shift[t],
                         *(value for k in ('node2','node3','gripper_base') for value in total[k][t])])
        return dict(id=self.tag.removesuffix('_step'), success=self.summary['passed'],
                    pause_ms=self.summary['capture'].get('pause_ms', 0.),
                    node3=self.time[event] if event is not None else None,
                    events=self.time[self.reset[self.reset >= a]].tolist(),
                    held=self.summary['best_hold'], data=np.round(rows, 5).tolist())


def write_table(file, rows):
    with file.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder', type=Path)
    p.add_argument('baseline', type=Path)
    args = p.parse_args()
    summary, events, panels = [], [], []
    files = sorted(args.folder.glob('*_step.npz'), key=lambda f: (f.name.startswith('nominal'), f.name))
    if not files:
        p.error('contact traces not found')
    for file in files:
        d = Diagnostic(file, args.baseline)
        tag = dict(run=d.tag, passed=d.summary['passed'])
        summary.append({**tag, **d.settled_window()})
        for crossing in d.events:
            a, b = (round(crossing[k]/d.dt) for k in ('start_s', 'end_s'))
            events.append({**tag, **d.window(a, b), 'evaluator_crossing_mm': crossing['center_mm']})
        panels.append(d.panel())
        print(file.stem, 'baseline identical, contacts analyzed')
    write_table(args.folder/'settling.csv', summary)
    write_table(args.folder/'crossings.csv', events)
    template = Path(__file__).with_suffix('.html').read_text()
    data = json.dumps(panels, allow_nan=False, separators=(',', ':')).replace('<', r'\u003c')
    (args.folder/'contacts.html').write_text(template.replace('/*CAPTURES*/', data))


if __name__ == '__main__':
    main()
