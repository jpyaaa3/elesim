"""Resolve jaw unloading and roll deceleration in two planted traces.

Read the derived full-rate axial traces from wide_lift_drain. Query the
six-contact model for a hypothetical cylinder rigidly following the roll
of the arm in the observed location. This only tests a particular contact
geometry, and does not resolve actuator tracking or predict a verdict.
"""
from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

from .reuse import digest
from .wide_lift_audit import _local, _rot
from .wide_lift_drain import MASS
from .wide_lift_seat import saddle
from .wide_lift_spatial import model


def required_load(d, q3, y_mm, beta_deg, omega, alpha, *, outer=False):
    """Minimum distal normal load, with rad/s and rad/s² about roll X."""
    _, _, force, moment = model(d, q3, (-46., 22.))
    z_mm = saddle(d, q3, .15)['center_xz_mm'][1]
    beta = np.deg2rad(beta_deg)
    fy = MASS*((-alpha*z_mm-omega**2*y_mm)*.001-9.81*np.sin(beta))
    fz = MASS*((alpha*y_mm-omega**2*z_mm)*.001+9.81*np.cos(beta))
    inertia = MASS*(3.*(d/2000.)**2+1.1**2)/12.
    # The moment matrix refers to Y = 0 on the cylinder axis, in N mm.
    mx = fz*y_mm+1000.*inertia*alpha
    n = 32
    phase = np.arange(n)*2.*np.pi/n
    radius = .5 if outer else .5*np.cos(np.pi/n)
    walls = np.column_stack((np.full(n, -radius), np.cos(phase), np.sin(phase)))
    target = np.zeros(18)
    target[[12, 15]] = 1.
    lp = linprog(target, A_eq=np.vstack((force, moment)), b_eq=[0., fy, fz, mx, 0., 0.],
                 A_ub=np.kron(np.eye(6), walls), b_ub=np.zeros(6*n),
                 bounds=[(0., None), (None, None), (None, None)]*6, method='highs')
    if not lp.success:
        raise ValueError(lp.message)
    return float(lp.fun)


def fit(openings_deg, measured_N, beta_deg):
    """Fit the compressed part of a pressure-versus-opening curve."""
    u, p = np.asarray(openings_deg), np.asarray(measured_N)
    if (u.ndim != 1 or u.shape != p.shape or len(u) < 3 or np.ptp(u) <= 0.
            or not np.all(np.isfinite(u+p)) or np.any(p <= 0.)):
        raise ValueError('Need loaded samples at different opening angles')
    b, a = np.polyfit(u, p, 1)
    if b >= 0.:
        raise ValueError('No measured unloading slope')
    beta = np.deg2rad(beta_deg)
    limit = max(0., MASS*9.81*(np.sin(beta)/.5-np.cos(beta))/2.)
    return dict(intercept_N=a, slope_N_deg=b, limit_N=limit, threshold_deg=(limit-a)/b,
                detach_deg=-a/b, max_residual_N=np.max(abs(p-a-b*u)))


def transitions(report, data):
    """Use the measured D175 pre-release branch only, at each nominal XY."""
    rows = []
    methods = ['dip_5_15_0_1', 'dip_5_15_0_1.5', 'dip_5_15_0_2', 'dip_5_15_0_3']
    for point in (1, 21, 45):
        lanes = {r['method']: r['lane'] for r in report['rows'] if r['point'] == point}
        indices = [lanes[m] for m in methods]
        pressure = [data[f'{i}_upper_N'] for i in indices]
        sine = data[f'{indices[-1]}_gravity_N']/(MASS*9.81)
        beta = np.rad2deg(np.arcsin(np.clip(sine, -1., 1.)))
        for t in (905, 910, 914, 918, 920, 925, 930, 940):
            means = [float(np.mean(p[t-2:t+3])) for p in pressure]
            values = fit([1., 1.5, 2., 3.], means, beta[t])
            rows.append(dict(point=point, lanes=indices, tick=t, beta_deg=beta[t],
                             pressures_N=means, **values))
    return rows


def history(raw, data, lane, d, q3, ticks):
    upper = data[f'{lane}_upper_N']
    arm = raw['poses'][lane, :len(upper), raw['links'].tolist().index('wedge')].astype(float)
    cylinder = raw['samples'][lane, :len(upper)].astype(float)
    x, y, z = _local(arm, cylinder[:, :3]).T*1000.
    axis = _rot(arm)
    beta = np.arcsin(-axis[:, 2, 1])
    omega = -np.gradient(beta, .01)
    alpha = np.gradient(omega, .01)
    obj = np.einsum('nji,nj->ni', axis, -_rot(cylinder)[:, :, 2])
    tilt = np.rad2deg(np.arctan2(obj[:, 2], obj[:, 1]))
    rows = []
    for t in ticks:
        s = slice(t, t+10)
        means = {k: float(np.mean(v[s])) for k, v in dict(
            x_mm=x, y_mm=y, z_mm=z, tilt_deg=tilt, beta_deg=np.rad2deg(beta),
            omega=omega, alpha=alpha, upper_N=upper).items()}
        means.update(tick=t, lane=lane)
        args = (d, q3, means['y_mm'], means['beta_deg'], means['omega'], means['alpha'])
        means.update(outer_N=required_load(*args, outer=True), inner_N=required_load(*args))
        rows.append(means)
    return rows


def run(root):
    out = root/'lift'/'braking.json'
    if out.exists():
        raise FileExistsError(out)
    result = dict(source_sha256=digest(Path(__file__)))
    for name, d, q3, method, ticks in (
            ('free-droptrace-175', 175., -5., 'dip_5_15_0_3', (980, 990, 1000, 1100, 1200, 1210, 1220)),
            ('free-cetrace-225', 225., -3., 'aim', (1180, 1190, 1200, 1210, 1220))):
        src = root/'lift'/f'{name}-drift.json'
        report = json.loads(src.read_text())
        trace = root/'out'/f'{name}.npz'
        if (digest(trace) != report['trace_sha256'] or report['key'] != name or not report['free']
                or report['stance'] != 'planted_feedback'):
            raise ValueError('Trace changed or not a planted run')
        lane, = (r['lane'] for r in report['rows'] if r['point'] == 21 and r['method'] == method)
        npz = src.with_suffix('.npz')
        with np.load(npz, allow_pickle=False) as data, np.load(trace, allow_pickle=False) as raw:
            entry = dict(derived_sha256=digest(npz), report_sha256=digest(src),
                         history=history(raw, data, lane, d, q3, ticks))
            if d == 175.:
                entry['fit'] = transitions(report, data)
            result[name] = entry
    with out.open('x') as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write('\n')


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    run(**vars(parser.parse_args()))
