"""Decode a D100 PTY capture, keeping every Goal Position update in time order."""
import hashlib
import json

import numpy as np

LIMITS = np.array([.008, .12, .12, .12])


def recorded_closure(folder, current, reference):
    """Only admit exact Pilot uploads for the two known 179 profiles."""
    sent = json.loads((folder/'pilot.json').read_text())
    if isinstance(sent[0][3], dict):
        q = [p for r in sent if r[3]['op'] == 'chunk' for p in r[3]['points']]
    else:
        q = [r[3] for r in sent]
    if np.array_equal(q, current):
        return True
    if np.array_equal(q, reference):
        return False
    raise ValueError(f'Unknown Robot D100 upload in {folder.name}')


def _prepared_clock(folder, pilot, robot, path):
    """Match the upload by identity, but time every write on Jetson alone."""
    received = robot['received']
    assert len(pilot) == len(received) and all(r[4] for r in received)
    assert all((s[0], s[3]) == (r[0], r[3]) for s, r in zip(pilot, received))
    starts = [i for i, r in enumerate(received) if r[3]['op'] == 'start']
    assert len(starts) == 1 and starts[0] > 0
    start = starts[0]
    launch = received[start]
    key = launch[3]['id']
    assert all(r[3]['id'] == key for r in received)
    assert all(r[3]['op'] == 'keepalive' for r in received[start+1:])
    q = []
    for _, _, _, chunk, _, writes in received[:start]:
        assert chunk['op'] == 'chunk' and chunk['offset'] == len(q) and writes == 0
        assert chunk['period_us'] == 10000 and chunk['count'] == len(path)
        q.extend(chunk['points'])
    assert np.array_equal(q, path)
    assert any(t <= launch[1] and report == dict(id=key, state='ready', received=len(q), consumed=0)
               for t, report in robot['progress'])
    assert any(report == dict(id=key, state='completed', received=len(q), consumed=len(q))
               for _, report in robot['progress'])
    assert len(robot['goal_profiles']) == len(robot['goals'])
    assert all(len(row) >= 4 and all(v == 0 for _, v in row[:4]) for row in robot['goal_profiles'])
    pause = json.loads((folder/'acks.json').read_text()).get('pause')
    # The timestamp after applying START follows the native clock arming.
    # Upload and profile switching precede it. Pilot's clock has a different epoch.
    assert launch[1] <= launch[2] < robot['goals'][0][0]
    return launch[2], (pause[1]-pause[0])*1000 if pause else 0.


def retime_closure(path, expected, end, *, bend2_only=False):
    """Resample only the last 179 Bend stroke on the original 100 Hz grid."""
    start, stop = 1124, 1469
    if not start < end < stop:
        raise ValueError('Bend finish must be a sample strictly inside 1124..1469')
    if not np.all(path[stop:, 2:] == path[stop, 2:]):
        raise ValueError('Expected fixed final D100 Bend commands')
    axes = slice(3 if bend2_only else 2, 4)
    # Select whole original samples, including their native encoder rounding.
    indices = np.arange(len(path))
    indices[start:end] = np.rint(np.linspace(start, stop, end-start+1)[:-1])
    indices[end:stop] = stop
    q, ticks = path.copy(), expected.copy()
    q[:, axes] = path[indices, axes]
    ticks[:, axes] = expected[indices, axes]

    def sequence(rows):
        bend = rows[start:stop+1, axes]
        return bend[np.r_[True, np.diff(bend, axis=0).any(axis=1)]]

    if not np.array_equal(sequence(ticks), sequence(expected)):
        raise ValueError('Bend retiming skipped a motor goal')
    return q, ticks


def preload_bend2(path, expected, bank, extra):
    """Add a temporary closing bias to Bend2, released before the last command."""
    if extra <= 0 or not np.isfinite(extra):
        raise ValueError('Expected positive Bend2 bias in encoder ticks')
    # Two half-cosine ramps. Retain the untouched #179 timing even in the middle.
    i = np.arange(len(path))
    phase = np.clip(np.minimum(i-1124, 1460-i)/68., 0., 1.)
    bias = .5 * extra * (1. - np.cos(np.pi*phase))
    q, ticks = path.copy(), expected.copy()
    active = bias > 0.
    q[active, 3] -= bias[active] / bank.scale[3]
    oriented = (q[active, 3]-bank.origin[3])*bank.scale[3] + bank.base_ticks[3]
    if (oriented < 0.).any() or (q[active, 3] < bank.target_low[3]).any():
        raise ValueError('Bend2 bias exceeds travel')
    ticks[active, 3] = 4095 - np.rint(oriented).astype(int)
    return q, ticks


def timeline(folder, path, bank, *, nominal=False, bend_end=None, bend2_only=False, bend2_bias=None):
    pilot = json.loads((folder/'pilot.json').read_text())
    robot = json.loads((folder/'robot.json').read_text())
    goals = robot['goals']
    prepared = isinstance(pilot[0][3], dict)
    if prepared:
        origin, pause_ms = _prepared_clock(folder, pilot, robot, path)
    else:
        origin = pilot[0][1]
        pilot_time = np.array([p[1]-origin for p in pilot])
        assert np.array_equal(np.array([p[3] for p in pilot]), path)
        assert np.array_equal([p[2] for p in pilot], np.arange(1, 2002))
        assert np.all(np.diff(pilot_time) > 0)
    packet_time = np.array([s - origin for s, _ in goals])
    raw = np.array([ticks for _, ticks in goals], dtype=int)
    expected = np.load(folder/'expected.npy', allow_pickle=False)
    assert path.shape == expected.shape == (2001, 4)
    assert np.all(np.diff(packet_time) > 0)
    assert packet_time[0] > 0 and packet_time[-1] < 20.
    # ID 4 is the reversed XM540. The simulated motor bank uses oriented ticks.
    oriented = expected.copy()
    oriented[:, 3] = 4095 - oriented[:, 3]
    # A centred shaft lies at exactly 2047.5 ticks. Decode the captured register,
    # never re-round a floating point tie using the virtual transmission ratio.
    residual = np.abs((path-bank.origin)*bank.scale+bank.base_ticks-oriented)
    assert residual.max() <= .5 + 1e-9, (residual.max(axis=0), bank.scale)
    changed = np.flatnonzero(np.diff(expected, axis=0).any(axis=1))+1
    assert np.array_equal(raw, expected[changed])
    experiment = {}
    if bend_end is not None or bend2_bias is not None:
        if not prepared:
            raise ValueError('Bend trials require a preloaded 179 capture')
        if bend2_bias is None:
            path, ticks = retime_closure(path, expected, bend_end, bend2_only=bend2_only)
        else:
            if bend_end is not None:
                raise ValueError('Use one Bend adjustment at a time')
            path, ticks = preload_bend2(path, expected, bank, bend2_bias)
            bend2_only = True
        updated = np.flatnonzero(np.diff(ticks, axis=0).any(axis=1))+1
        # Preserve actual timestamps at all surviving write indices. The PTY
        # didn't see the new writes, so estimate those times between neighbours.
        assert changed[0] <= updated[0] and updated[-1] <= changed[-1]
        packet_time = np.interp(updated, changed, packet_time)
        experiment = dict(bend_end=bend_end, bend2_only=bend2_only, bend2_bias=bend2_bias,
                          estimated_writes=0 if nominal else int(np.sum(~np.isin(updated, changed))),
                          trial_sha256=hashlib.sha256(path.astype('<f8').tobytes()).hexdigest())
        changed, raw = updated, ticks[updated]
    if nominal:
        pilot_time = np.arange(len(path))*.01
        packet_time = pilot_time[changed]
    shaft = np.vstack([expected[0], raw])
    shaft[:, 3] = 4095 - shaft[:, 3]
    decoded = (bank.origin + (shaft-bank.base_ticks)/bank.scale).clip(bank.target_low, bank.high)
    assert np.array_equal(np.rint((decoded-bank.origin)*bank.scale+bank.base_ticks), shaft)
    grid = np.arange(round(20./bank.dt)+1)*bank.dt
    latched = np.searchsorted(packet_time, grid, side='right')
    edges = np.flatnonzero(np.diff(latched))+1
    assert np.array_equal(latched[edges], np.arange(1, len(raw)+1))
    delay = grid[edges]-packet_time
    targets = decoded[latched]
    if prepared:
        # There is no per-waypoint Pilot dispatch. Associate each recorded
        # write with the original, unrounded q which produced that tick.
        requested = path[np.r_[0, changed][latched]]
    else:
        requested = path[np.searchsorted(pilot_time, grid, side='right')-1]
        assert np.array_equal(requested[-1], path[-1])
    info = dict(capture=folder.name, nominal=nominal, dt_s=bank.dt, updates=len(edges),
                packet_sha256=hashlib.sha256((folder/'robot.json').read_bytes()).hexdigest(),
                max_latch_delay_ms=1000*delay.max(), mean_latch_delay_ms=1000*delay.mean(),
                last_packet_s=packet_time[-1])
    if prepared:
        info.update(prepared=True, pause_ms=0. if nominal else pause_ms,
                    time_origin='nominal' if nominal else 'robot_start_applied',
                    first_packet_s=packet_time[0], start_applied_s=origin)
        info.update(experiment)
    return targets, requested, info


def metrics(actual, commands, dt):
    errors = np.abs(actual-commands)
    bad = np.flatnonzero((errors > LIMITS).any(axis=1))
    return dict(peak=errors.max(axis=0).tolist(),
                first_excess_s=float(bad[0]*dt) if len(bad) else None,
                first_axis=int(np.argmax(errors[bad[0]]/LIMITS))+1 if len(bad) else None,
                peak_s=(errors.argmax(axis=0)*dt).tolist())
