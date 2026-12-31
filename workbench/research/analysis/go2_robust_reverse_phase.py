"""Replay the phase probe, independently check authority, score observed stops."""
from argparse import ArgumentParser
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from ..experiments.go2_robust_reverse_phase import AXES, LEGS, JOINT, LEG, ReversePhase, SWITCH
from ..experiments.go2_robust_reverse_phase_trials import registered
from .go2_compound_audit import measured_stop
from .go2_robust_acceptance_registry import fingerprint, read, require
from .go2_robust_acceptance_trials import home_score, stand_window
from .go2_robust_straight import contact_travel, first, NAMES
from .go2_robust_straight_probes import check_pair, state


def _data(path):
    with np.load(path, allow_pickle=False) as value:
        return dict(value)


def authority(z, observed, sent, gait, role):
    """Use raw contact and encoder measurements, not controller flags."""
    count = len(sent)
    records = z['r_phase_axis']
    legs = z['r_phase_leg']
    for name, labels in [('axes', AXES), ('legs', LEGS)]:
        np.testing.assert_array_equal(z['r_phase_'+name], labels)
    require(records.shape == (count, len(AXES), 12) and legs.shape == (count, 4, len(LEGS))
            and np.isfinite(records).all() and np.isfinite(legs).all(), 'invalid phase trace')
    raw, kp, kd, tau, room, angle, request, delta, effort, output = records.transpose(1, 0, 2)
    age = np.arange(count)
    position = age[:, None] >= SWITCH
    np.testing.assert_array_equal(sent[:, 1], position[:, 0])
    np.testing.assert_array_equal(sent[:, 7:][:, JOINT], output)
    np.testing.assert_allclose(kp, np.where(position, gait.ref['kp'], 50.))
    np.testing.assert_allclose(kd, np.where(position, gait.ref['kd'], np.sqrt(50./80.)))
    q, dq = observed[:, 20:32], observed[:, 32:44]
    expected = np.where(position, kp*(raw-q)-kd*dq, raw)
    np.testing.assert_allclose(tau, expected, atol=1.e-6)
    np.testing.assert_allclose(kp*delta, effort, atol=1.e-8)
    np.testing.assert_allclose(raw+np.where(position, delta, effort), output, atol=1.e-9)
    low = np.clip(23.5*(-1.-dq/30.), -23.5, 0.)
    high = np.clip(23.5*(1.-dq/30.), 0., 23.5)
    target = np.where(position, raw, q+(tau+kd*dq)/kp)
    bottom, top = gait.policy.bounds[:, JOINT]
    np.testing.assert_allclose(room, np.minimum(high-tau, tau-low), atol=1.e-6)
    np.testing.assert_allclose(angle, np.minimum(target-bottom, top-target), atol=1.e-6)
    require(np.all(tau+effort <= high+2.e-5) and np.all(tau+effort >= low-2.e-5)
            and np.all(abs(delta) <= np.maximum(angle, 0.)+1.e-9)
            and np.all(delta*request >= 0.) and np.all(abs(delta) <= abs(request)+1.e-10),
            'motor or joint authority exceeded')
    extended = np.vstack((np.zeros((2, 12)), delta))
    peak = float(abs(delta).max(initial=0.))
    slew = max(float(abs(extended[h:]-extended[:-h]).max(initial=0.)) for h in (1, 2))
    require(peak <= .00995+1.e-10 and slew <= .01 and not delta[90:].any()
            and not delta[SWITCH:SWITCH+1].any(), 'unbounded or late correction')
    odd = age[1::2]
    require(np.all(abs(delta[odd]) <= abs(delta[odd-1])+1.e-10)
            and np.all(delta[odd]*delta[odd-1] >= 0.), 'new action during held interval')
    load = observed[:, 10:14]
    previous = np.vstack((np.zeros((1, 4)), load))[:-1]
    firm = (load >= 10.) & (previous >= 10.)
    witnesses = firm[:, [1, 0, 3, 2]] & (firm.sum(1)[:, None]-firm.astype(int) >= 2)
    active = delta.reshape(-1, 3, 4).any(axis=1)
    before, after = active & ~position, active & position
    relief = before & (legs[:, :, 9] > 0.)
    require(not np.any(before & ((load <= 5.) | (previous <= 1.)))
            and not np.any(relief & ~witnesses), 'uncertified support correction')
    feet = observed[:, 44:56].reshape(-1, 4, 3)
    descent = np.diff(feet[:, :, 2], axis=0, prepend=feet[:1, :, 2]) < 0.
    level = np.array([np.median(f[l > 5., 2]) if np.any(l > 5.) else f[:, 2].min()
                      for f, l in zip(feet, load, strict=True)])
    free = (load <= 1.) & (feet[:, :, 2]-level[:, None] > .002)
    require(not np.any(after & ~(free & descent & firm.any(1)[:, None])),
            'touchdown changed a loaded, rising, or unsupported leg')
    require((role == 'landing' or not after.any()) and (role != 'zero' or not active.any()),
            'wrong intervention phase')
    return dict(peak_rad=peak, slew_rad=slew, first_active=first(active.any(1)),
                support_ticks=int(before.any(1).sum()), relief_ticks=int(relief.any(1).sum()),
                air_ticks=int(after.any(1).sum()), first_air=first(after.any(1)),
                support_legs={leg: first(before[:, j]) for j, leg in enumerate(NAMES)})


def _phase_state(row):
    # HomeGait.sample returns the packet's float32 position and velocity.
    # Landing prediction adds these before promotion by the support center.
    sample = state(row)
    for attr in ('pos','world_velocity'):
        value = getattr(sample,attr)
        delivered = value.astype(np.float32)
        np.testing.assert_array_equal(value,delivered)
        setattr(sample,attr,delivered)
    return sample


def replay(z, c, gait, *, dry):
    n, spec = c['n'], c['r_robust_straight']
    observed, sent = z['rows'][n:-1], z['write'][n:].copy()
    require(len(observed) == len(sent) > 0 and np.all(z['write'][:, 0] == 1)
            and np.all(z['source'][:, 0] == 3), 'missing sole Home writer')
    controller = ReversePhase(spec, float(z['r_heading']), _phase_state(observed[0]), gait.ref)
    for k, (row, w) in enumerate(zip(observed, sent, strict=True)):
        raw = w[7:].copy() if dry else z['r_phase_axis'][k, 0, LEG]
        out = controller.command(k, _phase_state(row), gait, raw, bool(w[1]))
        if dry:
            w[7:] = out
        else:
            np.testing.assert_allclose(w[7:], out, atol=2.e-6, rtol=0.)
    calc = controller.export()
    if not dry:
        for field in ('r_phase_axis', 'r_phase_leg'):
            np.testing.assert_allclose(z[field], calc[field], atol=2.e-6, rtol=1.e-6)
    return authority(calc if dry else z, observed, sent, gait, spec['role'])


def _score(path, c, z, stand):
    n = c['n']
    info, failures = home_score(path, c, n)
    chosen = ('completed', 'stand_s', 'distance_pass', 'cycle_net_deg', 'cycle_mean_deg',
              'stop_error_mm', 'front_bearing_before_lift', 'front_unloaded_after_transfer_ms')
    result = {k: info.get(k) for k in chosen}
    rows = z['rows']
    stop = rows[n:]
    slip = contact_travel(stop[:, 10:14], stop[:, 44:56].reshape(-1, 4, 3))
    t = first((slip > 10.).any(1))
    foot = None if t is None else int(np.argmax(slip[t]))
    result.update(slip_mm=float(slip.max()), early_slip_mm=float(slip[:SWITCH+1].max()),
                  first_slip=t, first_foot=None if t is None else NAMES[foot],
                  first_load_N=None if t is None else float(stop[t, 10+foot]))
    if info['completed']:
        ready = measured_stop(rows, stand)
        np.testing.assert_array_equal(ready, rows[:, 9])
        hold, events = stand_window(ready[n+1:], n)
        result.update(hold)
        failures.extend(events)
    return dict(result, passed=bool(info['completed'] and not failures), violations=sorted(failures))


def audit(folder, prior, *, dry=False):
    """A dry replay reports activation opportunities only, never physical passes."""
    plan = folder/'plans'/(folder.name+'.json')
    cases = registered(prior)
    require(read(plan) == cases, 'changed reverse phase registration')
    src = folder/'src/home_gait'
    ref = _data(src/'loaded_stand.npz')
    bounds = _data(src/'forward_80_regulated_params.npz')['final_joint_limits']
    gait = SimpleNamespace(ref=ref, policy=SimpleNamespace(bounds=bounds))
    records = []
    for c in cases:
        name, n = c['name'], c['n']
        _, role, base = name.split('-', 2)
        original = prior/'results'/(base+'.npz')
        path = original if dry else folder/'results'/(name+'.npz')
        z = _data(path)
        if dry:
            require(json.loads(str(z['case']))['name'] == base, 'incorrect dry reference')
        else:
            require(json.loads(str(z['case'])) == c and str(z['plan_hash']) == fingerprint(plan),
                    'unregistered result')
        row = dict(name=name, sha256=fingerprint(path), dry=dry)
        row.update(replay(z, c, gait, dry=dry))
        if not dry:
            pair = check_pair(z, _data(original), n, role != 'zero')
            require(pair['first_write'] == row['first_active'], 'unexpected first motor change')
            row.update(pair)
            if role == 'landing':
                other = _data(folder/'results'/('phase-support-'+base+'.npz'))
                # The second intervention must not affect early braking.
                until = row['first_air']
                if until is None:
                    require(len(other['rows']) == len(z['rows']), 'unexplained truncation')
                    until = len(z['write'])-n
                for key, size in [('rows', n+until+1), ('write', n+until)]:
                    np.testing.assert_array_equal(z[key][:size], other[key][:size])
            row.update(_score(path, c, z, ref))
        records.append(row)
    return records


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('prior', type=Path)
    parser.add_argument('--dry', action='store_true')
    args = parser.parse_args()
    rows = audit(args.folder, args.prior, dry=args.dry)
    dest = args.folder/'checks'/('static.json' if args.dry else 'assessment.json')
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(rows, indent=2, default=lambda x: x.item(), allow_nan=False)+'\n')
    for rec in rows:
        print(rec['name'], rec['support_ticks'], rec['relief_ticks'], rec['air_ticks'],
              rec.get('slip_mm'), rec.get('cycle_net_deg'), rec.get('passed'))
