"""Predeclared Go2 E1–E4 physics, scoring clocks and balanced controls.

No simulator import, network, worklist scanning or random draw at import time.
Each event and score interval uses 100 Hz ticks, with exclusive end indices.
The public roster carries no random numbers or realized environment values.
"""
from collections import Counter, defaultdict
from copy import deepcopy
from hashlib import sha256
from itertools import product
import json
import math
from random import Random
import struct


DIRECTIONS = ('WQ', 'WE', 'SQ', 'SE', 'AQ', 'AE', 'DQ', 'DE')
THREE = tuple(''.join(k) for k in product('WS', 'AD', 'QE'))
REVERSES = ('WS', 'SW', 'AD', 'DA', 'QE', 'EQ', 'WW', 'SS')
PHASES = ('off_walk', 'off_prebrake', 'off_decel', 'off_land')
DELAYS = (10, 20, 'dynamic')
FEET = ('FL', 'FR', 'RL', 'RR')
TERRAIN = ('climb', 'descent', 'cross', 'undulation')
DOMAINS = tuple('H' + str(i) for i in range(1, 5)) + tuple('P' + str(i) for i in range(1, 7)) + ('X1', 'X2')
ARM_CERTIFICATE = 'b0cc3888066f43fe9a8160540b587a1a66c40eabdb5b500f4af058e423c77eef'
# Name, release, preparation ticks, initial yaw. These are inputs to R's
# existing trajectory generator. A fresh floor draw preserves its timing.
PRIMITIVES = {
    'W': ('forward', 1452, 78, -.06), 'S': ('backward', 312, 78, -.06),
    'A': ('left', 1440, 150, 0.), 'D': ('right', 1440, 150, 0.),
    'WA': ('forward_left', 600, 100, 0.), 'WD': ('forward_right', 600, 87, .05),
    'SA': ('backward_left', 600, 100, 0.), 'SD': ('backward_right', 600, 100, 0.),
    'Q': ('ccw', 587, 150, 0.), 'E': ('cw', 584, 150, 0.),
    'PW': ('shift_forward', 900, 100, .05), 'PS': ('shift_backward', 900, 100, .05),
    'PA': ('shift_left', 900, 250, 0.), 'PD': ('shift_right', 900, 250, 0.),
}
SHIFTS = {'PW': [.01, 0.], 'PS': [-.025, 0.], 'PA': [0., .025], 'PD': [0., -.025]}
# The diagonal start protocol above has a different pair of reference
# distances for each direction. These come from the pinned newR inputs.
LIMITS_CM = {
    'WA': [9.230799227952957, 10.542848706245422],
    'WD': [12.058773636817932, 12.16711476445198],
    'SA': [13.02047073841095, 13.236619532108307],
    'SD': [12.508666515350342, 12.666089832782745],
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def encode(obj):
    return json.dumps(obj, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def digest(obj):
    return sha256(encode(obj)).hexdigest()


def velocity(key):
    if key in SHIFTS:
        return [0., 0., 0.]
    return [scale * ((pos in key) - (neg in key)) for scale, pos, neg in
            ((.8, 'W', 'S'), (.35, 'A', 'D'), (.8, 'Q', 'E'))]


def roster():
    """Locations and denominator for all roles, in sampling order."""
    slots = []
    counts = Counter()

    def add(suite, group, draw, key, **kw):
        counts[suite] += 1
        roles = ['candidate']
        if group == 'F':
            roles += ['CTS', 'D0', 'D2', 'MPPI']
        if group == 'R':
            roles += ['RHome', 'RFixed']
        if suite == 'E2':
            roles += ['D2', 'off']
            # One Latin diagonal per independent block, changing paired
            # directions across blocks without looking at held-out results.
            if (DIRECTIONS.index(key) + 3*draw) % 8 == kw['family'] - 1:
                roles.extend(PHASES)
        slots.append(dict(id=f'{suite}-{counts[suite]:03d}', suite=suite, group=group,
                          draw=draw, key=key, roles=roles, **kw))

    for draw, key in product(range(5), DIRECTIONS):
        add('E1', 'F', draw, key)
    for key in DIRECTIONS:
        add('E1', 'boot', 0, key)
    for key in PRIMITIVES:
        add('E1', 'R', 0, key)
    for draw, key in product(range(3), DIRECTIONS):
        add('E1', 'V', draw, THREE[DIRECTIONS.index(key)] if draw == 2 else key)
    for draw, key, reverse in product(range(2), DIRECTIONS, (False, True)):
        add('E1', 'T', draw, key, reverse=reverse)
    for number, reversal in enumerate(REVERSES):
        add('E1', 'flip', number, reversal[0], reversal=reversal)
    for family, key in product(DOMAINS, ('WQ', 'DE')):
        add('E1', family[0], 0, key, domain=family)
    for b, family, key in product(range(3), range(1, 9), DIRECTIONS):
        add('E2', str(family), b, key, block=b, family=family)
    for draw, shape, key in product(range(3), TERRAIN, 'WSAD'):
        add('E3', shape, draw, key)
    for draw, key in product(range(3), DIRECTIONS):
        add('E4', str(draw+1), draw, key)
    require(counts == {'E1': 150, 'E2': 192, 'E3': 48, 'E4': 24}, 'invalid inventory')
    return slots


def _f32(v):
    value = struct.unpack('!f', struct.pack('!f', float(v)))[0]
    require(math.isfinite(value), 'non-finite physical value')
    return 0. if value == 0 else value


def coarse_signature(c):
    """Conservative collision check, also covering the previous plan format.

    Even new disturbance, gain, start and observation settings do not permit
    reusing the same friction, release and command history. Exclude RNG labels.
    """
    if isinstance(c.get('condition'), dict):
        c = c['condition']
    cmd = c['cmd'] if 'cmd' in c else velocity(c.get('key', ''))
    switch = [[int(t), list(map(_f32, v))] for t, v in c.get('switch', [])]
    return digest([int(c.get('n', 350)), _f32(.8*c.get('mu', 1.)), list(map(_f32, cmd)),
                   switch, list(map(_f32, c.get('displacement') or []))])


def _rng(seed, label):
    return Random(sha256(seed + b'/' + label.encode('ascii')).digest())


def _levels(generator, count, lo, hi):
    """Randomized strata include the two extremes and the midpoint."""
    values = [lo, (lo+hi)/2, hi]
    values.extend(generator.uniform(lo, hi) for _ in range(count-3))
    generator.shuffle(values)
    return values


def _settings(seed):
    # Draw from independent streams so direction, delay family, load, gain,
    # and the disturbance direction cannot be inferred from one another.
    slots = [c for c in roster() if c['suite'] == 'E2']
    table = {c['id']: {} for c in slots}
    order = list(range(64))
    _rng(seed, 'delay').shuffle(order)
    for j, c in enumerate(slots):
        table[c['id']]['delay'] = DELAYS[(order[j % 64]+c['block']) % 3]

    def assign(field, families, values):
        positions = [c['id'] for c in slots if c['family'] in families]
        for name, value in zip(positions, values, strict=True):
            table[name][field] = value

    def levels(field, groups, lo, hi):
        assign(field, groups, _levels(_rng(seed, field), 24*len(groups), lo, hi))

    def shuffle(field, groups, labels):
        values = list(labels) * (24*len(groups)//len(labels))
        _rng(seed, field).shuffle(values)
        assign(field, groups, values)

    for field, bounds in (('mu', (.93, 1.07)), ('gain', (.95, 1.025)), ('gyro_sigma', (.004, .012))):
        levels(field, range(1, 9), *bounds)
    levels('upper_mass_kg', (3, 5, 8), 4.525, 4.725)
    levels('offset_mm', (4,), 1., 7.68)
    levels('impulse_ns', (1, 2, 4, 5, 8), .50, .90)
    shuffle('offset_axis', (4,), ('+x', '-x', '+y', '-y'))
    shuffle('push_axis', (1, 2, 4, 5, 8), ('+x', '-x', '+y', '-y'))
    shuffle('push_mode', (1, 2, 4, 5), ('travel', 'transfer', 'brake'))
    shuffle('push_mode8', (8,), ('transfer', 'brake'))
    return table


def _arm(c, mode):
    c['pose'] = 'capture' if mode == 'capture' else 'home'
    c['dynamic'] = mode == 'roundtrip'


def arm_certificate():
    """Recheck the installed trajectory specification against the previous audit."""
    from .go2_compound_domains import certify_arm

    cert = certify_arm()
    require(cert['accepted'] and digest(cert) == ARM_CERTIFICATE, 'arm path or model changed')
    return cert


def _push(rng, c, mode, axis, impulse):
    e = dict(type='push', reference='body_com', axis=axis, duration=10, trigger=mode,
             impulse_ns=impulse, frame='world')
    if mode == 'transfer':
        # Both arms use the same event rule, not a tick chosen after a result.
        # No event before the end of the search interval is a failed exposure.
        e.update(tick=rng.randrange(100, 176), end_search=c['n']-15,
                 rule='first_load_crossing_from_le5_to_gt5_N')
    else:
        tick = dict(travel=rng.randrange(100, 200), brake=c['n']+rng.randint(-3, 10),
                    middle=rng.randint(1450, 1550))[mode]
        e.update(tick=tick)
    c['events'].append(e)


def _sensors(c, rng, relative=False):
    delay = c['delay']
    if delay == 'dynamic':
        initial = rng.choice([1, 2])
        joint = [[0, initial], [rng.randint(80, 130), 3-initial],
                 [rng.randint(215, 270), initial], [c['n']+rng.randint(-15, 5), 3-initial]]
    else:
        # E1 uses the existing Domain's tick count. E2 strata are in ms.
        joint = [[0, delay//10 if c['suite'] == 'E2' else delay]]
    if relative:
        imu = ([[t, 3-d] for t, d in joint] if len(joint)>1 else
               [[0, 3-joint[0][1]], [rng.randint(110, 160), joint[0][1]],
                [rng.randint(210, 290), 3-joint[0][1]]])
    else:
        imu = joint
    c['physical']['delay_ticks'] = dict(joints=joint, loads=joint, arm=joint, imu=imu)


def _one(c, rng):
    group, key, draw = c['group'], c['key'], c['draw']
    if group == 'R':
        mode, n, wait, heading = PRIMITIVES[key]
        c.update(r_mode=mode, n=n, wait=wait, settle=180, heading=heading,
                 displacement=SHIFTS.get(key), r_home=True, r_research_arm=False,
                 r_research_samples=False)
        if key in SHIFTS:
            c['r_group'] = 'planted4'
        if key in ('A', 'D'):
            c['r_group'] = 'lateral6'
        if key in LIMITS_CM:
            c.update(limits_cm=LIMITS_CM[key].copy(), reflected=False,
                     r_group='diagonal32', historical_precision=key != 'SD')
        if key in ('Q', 'E'):
            c.update(r_group='pivot48', phase_bin=(n-584) % 24)
        if key in ('W', 'S'):
            c.update(source=1, half=0, phase=(n//2) % 24,
                     r_group='brake140' if key == 'W' else 'back5')
        if key == 'W':
            c['walk20'] = False
    if group == 'V':
        factors = ((.37, .37, .73), (.82, .82, .46), (.5, .5, .5))[draw]
        c['cmd'] = [round(a*b, 8) for a, b in zip(c['cmd'], factors)]
    if group == 'T':
        solo, dual = velocity(key[0]), velocity(key)
        first, second = (dual, solo) if c['reverse'] else (solo, dual)
        k = 210+2*(rng.randrange(12)+12*draw)
        c.update(cmd=first, switch=[[k, second], [k+180, first]], n=k+380)
    if group == 'flip':
        a, b = c['reversal']
        k = rng.randrange(200, 241)
        if a != b:
            c.update(switch=[[k, velocity(b)]], n=k+200)
        else:
            c.update(switch=[[k, [0., 0., 0.]], [k+220, velocity(b)]], n=k+420)
    if group in ('H', 'P', 'X'):
        d = c['domain']
        c['mu'] = .93 if d in ('P1','X1') else 1.07 if d in ('P2','X2') else 1.
        c['gain'] = .95 if d == 'P3' else 1.
        c['gyro_sigma'] = .01 if d == 'P5' else 0.
        c['delay'] = 1 if d in ('P4', 'X1') else 0
        c['push'] = .5 if d in ('P6', 'X2') else 0.
        if d in ('H1', 'X1'):
            _arm(c, 'capture')
        if d in ('H2', 'X2'):
            _arm(c, 'roundtrip')
        if d == 'H3':
            c['physical']['upper_mass_kg'] = 4.725
        if d == 'H4':
            c['physical']['com_mm'][0] = 7.68
        if d in ('P6', 'X2'):
            c['events'].append(dict(type='push', frame='world', tick=100, duration=10,
                                    reference='body_com', acceleration_m_s2=.5,
                                    trigger='travel', axis='+y' if 'Q' in key else '-y'))
    if group == 'F':
        c['mu'] = rng.uniform(.93+.028*draw, .93+.028*(draw+1))
    if group == 'boot':
        c['independent_boot'] = True


def _two(c, rng, setting):
    f = c['family']
    p = c['physical']
    c.update({k:setting[k] for k in ('delay', 'mu', 'gain', 'gyro_sigma')})
    if f == 1:
        _arm(c, 'capture')
    if f in (2, 5):
        _arm(c, 'roundtrip')
    if f in (3, 5, 8):
        p['upper_mass_kg'] = setting['upper_mass_kg']
    if f == 4:
        axis = setting['offset_axis']
        p['com_mm']['xy'.index(axis[-1])] = setting['offset_mm']*(1 if axis[0]=='+' else -1)
    if f in (1, 2, 4, 5, 8):
        _push(rng, c, setting.get('push_mode', setting.get('push_mode8')),
              setting['push_axis'], setting['impulse_ns'])
    if f == 6:
        # Both materials exist throughout the run. A foot switches material
        # on its measured contact side of the plane, not on a timer.
        first = [.80+x for x in (-.052, -.018, .018, .052)]
        rng.shuffle(first)
        first[0] = round(.8*c['mu'], 10)
        for j in range(1,4):
            if abs(first[j]-first[0]) < .005:
                first[j] += .007 if first[j]<.8 else -.007
        second = [round(1.60-v, 10) for v in first]
        if abs(second[0]-first[0]) < .005:
            second[0] = .755
        p['foot_friction'] = first
        c['events'].append(dict(type='boundary', frame='start', axis=c['key'][0],
                                distance_m=.42 if c['cmd'][0] else .29,
                                after_friction=second, trigger='measured_foot_projection'))
    if f == 7:
        different = .95 if c['gain'] > .9875 else 1.025
        gains = [c['gain'], different] if rng.getrandbits(1) else [different, c['gain']]
        p['leg_gain'] = 2*gains


def terrain_height(terrain, along, left):
    """Static surface in metres in the commanded frame, including both flats."""
    if terrain['kind'] == 'flat':
        return 0.
    t = terrain
    u = along - t['start_m']
    width, length = t['ease_m'], t['core_m']
    # Half-cosine grade ramps integrate to a C1 surface with no edge step.
    def rise(x):
        return x/2 - width*math.sin(math.pi*x/width)/(2*math.pi)

    edge = max(0., min(width, u, length+2*width-u))
    blend = (1.-math.cos(math.pi*edge/width))/2.
    if t['kind'] == 'undulation':
        return .001*t['amplitude_mm']*blend*math.cos(2*math.pi*u/t['period_m'])
    grade = math.tan(math.radians(t['slope_deg']))
    if t['kind'] == 'cross':
        return grade*left*blend
    if u < width:
        integrated = rise(max(0., u))
    elif u < width+length:
        integrated = u-width/2
    else:
        integrated = length+width-rise(max(0., length+2*width-u))
    return grade*integrated


def _three(c, terrain_index):
    t = dict(kind=c['group'], axis=c['key'], start_m=.5, ease_m=.4, core_m=2.6,
             exit_m=3.9, frame='start', grid_m=.025)
    if c['group'] == 'undulation':
        t.update(amplitude_mm=(5, 10, 15)[terrain_index], period_m=.8)
    else:
        negative = c['group'] == 'descent' or (c['group']=='cross' and
                    (c['draw']+'WSAD'.index(c['key'])) % 2 == 0)
        t['slope_deg'] = (1+terrain_index)*(-1 if negative else 1)
    speed = max(map(abs, c['cmd']))
    t.update(core_window_m=[.9, 3.5], end_height_m=terrain_height(t, 5., 0.))
    c['physical']['terrain'] = t
    c['n'] = math.ceil(5.5 / (.01*speed))


def _four(c, rng, phase):
    c['phase'] = phase
    a = c['cmd']
    if c['group'] == '1':
        c.update(n=3000+2*phase, nominal_release=3000)
        _push(rng, c, 'middle', rng.choice(('+x', '-x', '+y', '-y')), rng.uniform(.5,.9))
    elif c['group'] == '2':
        axis = velocity(c['key'][0])
        c.update(n=1200+2*phase, nominal_release=1200,
                 switch=[[240,axis], [480,a], [720,[-v for v in a]], [960,[-v for v in axis]]])
    else:
        # The missing component is balanced over all eight sign combinations.
        x,y,w = a
        v = [math.copysign(.4, x or -y), math.copysign(.175, y or x), w/2]
        c.update(cmd=v, n=960+2*phase, nominal_release=960,
                 switch=[[370,[0.,0.,0.]], [590,[-v0 for v0 in v]]])


def _scoring(c):
    """Motion samples describe intervals. Stand and safety use endpoint states."""
    n, k, group = c['n'], c['key'], c['group']
    windows = [dict(kind='whole', start=0, end=n+221)]
    segments = [[0,c['cmd']], *c['switch'], [n,[0.,0.,0.]]]
    for (start, cmd), (end, following) in zip(segments, segments[1:]):
        if group == 'R':
            windows.append(dict(kind='primitive', start=0, end=n+221, key=k))
        elif not any(cmd):
            require(end-start==220, 'invalid intermediate stop')
            windows.extend(_stand_windows(start))
        elif c['suite']=='E3':
            v = max(map(abs,cmd))
            windows.append(dict(kind='terrain', start=math.ceil(1.55/(.01*v)),
                                end=math.floor(2.65/(.01*v)), cmd=cmd))
        elif c['suite']=='E4' and group=='1':
            # Start and end plus successive fixed sections for the worst window.
            starts = sorted({*range(150,n-199,200), n-200})
            windows.extend(dict(kind='track',start=t,end=t+200,cmd=cmd) for t in starts)
        elif group in ('T','flip') or c['suite']=='E4':
            windows.append(dict(kind='track', start=end-50,end=end,cmd=cmd))
        else:
            windows.append(dict(kind='track', start=150,end=350,cmd=cmd))
        if end<n:
            windows.append(dict(kind='transition',start=end-10,end=end+30,
                                tick=end,before=cmd,after=following))
    return windows+_stand_windows(n)


def _stand_windows(n):
    return [dict(kind='no_revocation',start=n+1,end=n+221),
            dict(kind='stand50',start=n+171,end=n+221),
            dict(kind='stand',start=n+121,end=n+221)]


def _hashes(c):
    command = {k:c[k] for k in ('cmd','switch','n','tail','displacement') if k in c}
    physical = {k:c[k] for k in ('pose','dynamic','physical','events','gyro_sigma','wait',
                'heading','half','source','settle','arm_certificate') if k in c}
    # Hash evaluated material parameters, with simulator float32 precision.
    physical = json.loads(encode(physical), parse_float=_f32)
    return dict(command_hash=digest(command), environment_hash=digest(physical),
                physical_hash=digest([command,physical]))


def _order(slots):
    # Rotate each pairing independently. The previous case need not have
    # the same controls. No reordering based on a measured performance.
    counts = Counter()
    for c in slots:
        key = tuple(c['roles'])
        n = counts[key] % len(key)
        counts[key] += 1
        c['order'] = c['roles'][n:]+c['roles'][:n]


def generate(seed, *, forbidden=()):
    """Expand one fixed draw. The public CLI never accepts a user-chosen seed."""
    require(isinstance(seed,bytes) and len(seed)==32, 'expected a 256-bit draw')
    certificate = arm_certificate()
    settings = _settings(seed)
    phases = list(range(24))
    _rng(seed,'phase').shuffle(phases)
    terrain = {}
    for kind,key in product(TERRAIN,'WSAD'):
        terrain[kind,key] = _rng(seed,kind+key).sample(range(3),3)
    slots, used = roster(), set(forbidden)
    _order(slots)
    for c in slots:
        rng = _rng(seed,c['id'])
        key = c['key']
        c.update(cmd=velocity(key),switch=[],tail=220,n=rng.randrange(350,397),
                 seed=rng.randrange(1<<30),noise_seed=rng.randrange(1<<30,1<<31),
                 pose='home',dynamic=False,delay=0,gain=1.,gyro_sigma=0.,
                 mu=rng.uniform(.93,1.07),events=[],
                 physical=dict(upper_mass_kg=4.5,com_mm=[0.,0.],terrain=dict(kind='flat')))
        if c['suite']=='E1':
            _one(c,rng)
            if c['group'] in ('H','X','P'):
                # The historic single-variable studies have fixed inputs.
                # Keep them and select a physically new release clock.
                for tick in rng.sample(range(350,451),101):
                    c['n'] = tick
                    if coarse_signature(c) not in used:
                        break
            if key in ('PA','PD'):
                common = _rng(seed,'shift_pair')
                c.update(mu=common.uniform(.93,1.07), seed=common.randrange(1<<30),
                         noise_seed=common.randrange(1<<30,1<<31))
        elif c['suite']=='E2':
            _two(c,rng,settings[c['id']])
        elif c['suite']=='E3':
            _three(c,terrain[c['group'],key][c['draw']])
        else:
            _four(c,rng,phases.pop())
        signature = coarse_signature(c)
        # Coarse collisions are deliberately expensive to avoid. Collision
        # repair is done before any trial and never in response to outcomes.
        if signature in used and c['suite']=='E2':
            n = c['n']
            for other in rng.sample(range(350,397),47):
                c['n'] = other
                signature = coarse_signature(c)
                if signature not in used:
                    for event in c['events']:
                        if event['trigger']=='brake':
                            event['tick'] += other-n
                        if event['trigger']=='transfer':
                            event['end_search'] += other-n
                    break
        require(signature not in used, 'duplicate physical condition')
        used.add(signature)
        p = c['physical']
        p.setdefault('foot_friction', [round(.8*c['mu'], 12)]*4)
        p.setdefault('leg_gain',[c['gain']]*4)
        _sensors(c,rng,c.get('family')==7)
        if c['dynamic'] or c['pose'] == 'capture':
            c['arm_certificate'] = deepcopy(certificate)
        if c['dynamic']:
            c['events'].append(dict(type='arm',tick=0,end=c['n'],path='home_capture_home'))
        c['windows'] = _scoring(c)
        c.update(_hashes(c))
    validate(slots,prior=forbidden)
    return slots


def _validate_sensors(c):
    p = c['physical']
    streams = p['delay_ticks']
    require(set(streams)=={'imu','joints','arm','loads'},'sensor channels')
    for schedule in streams.values():
        ticks = [t for t,d in schedule]
        require(ticks and ticks==sorted(set(ticks)) and ticks[0]==0 and
                all(type(t) is int and t<c['n']+220 and type(d) is int and d in (0,1,2)
                    for t,d in schedule),'out-of-range delay')
        require(all(abs(a[1]-b[1])==1 for a,b in zip(schedule,schedule[1:])),
                'future or reordered sample')
    require(streams['loads']==streams['arm']==streams['joints'],'unregistered relative lag')
    if c['delay']=='dynamic':
        require({d for t,d in streams['joints']if t<c['n']}=={1,2}, 'missing jitter')
    else:
        step = 10 if c['suite'] == 'E2' else 1
        require(type(c['delay']) is int and streams['joints'] == [[0, c['delay']//step]]
                and c['delay'] in (0, step, 2*step), 'wrong joint lag')
    require((streams['imu']!=streams['joints'])==(c.get('family')==7),'IMU skew')
    if c['suite']=='E2':
        require(all(d in (1,2) for seq in streams.values() for _,d in seq),'E2 lag bound')


def _validate_physics(c):
    _validate_sensors(c)
    p, events = c['physical'], c['events']
    mu, gains = p['foot_friction'], p['leg_gain']
    require(len(mu)==len(gains)==4 and all(.744-1e-12<=m<=.856+1e-12 for m in mu)
            and all(.95<=g<=1.025 for g in gains),'foot material or motor gain')
    require(.93<=c['mu']<=1.07 and .95<=c['gain']<=1.025 and
            abs(mu[0]-.8*c['mu'])<1.e-9 and c['gain']in gains,'nominal material')
    require(4.5<=p['upper_mass_kg']<=4.725 and len(p['com_mm'])==2 and
            math.hypot(*p['com_mm'])<=7.68,'upper body')
    require(c['pose'] in ('home','capture') and type(c['dynamic'])is bool,'arm')
    if c['pose'] == 'capture' or c['dynamic']:
        require(digest(c.get('arm_certificate')) == ARM_CERTIFICATE, 'arm certificate')
    else:
        require('arm_certificate' not in c, 'unexpected arm certificate')
    e = [v for v in events if v['type']=='push']
    arm = [v for v in events if v['type']=='arm']
    boundary = [v for v in events if v['type']=='boundary']
    require(len(events)==len(e)+len(arm)+len(boundary) and len(e)<=1,'unregistered event')
    require(arm==([dict(type='arm',tick=0,end=c['n'],path='home_capture_home')]
                  if c['dynamic'] else []),'arm path')
    for push in e:
        require(push['duration']==10 and push['axis']in ('+x','-x','+y','-y') and
                push['reference']=='body_com' and 0<push['tick']<c['n']+211,
                'push duration or direction')
        if push['trigger']=='transfer':
            require(push['tick']<push['end_search']==c['n']-15 and
                    push['rule']=='first_load_crossing_from_le5_to_gt5_N','load trigger')
        if c['suite']!='E1':
            require(.5<=push['impulse_ns']<=.9 and push['frame']=='world','body impulse')
            timing = {'transfer': (100, 175), 'brake': (c['n']-3, c['n']+10),
                      'travel': (100, 199), 'middle': (1450, 1550)}
            lo, hi = timing[push['trigger']]
            require(lo <= push['tick'] <= hi, 'wrong event clock')
    if c['suite']=='E2':
        f = c['family']
        require(.004<=c['gyro_sigma']<=.012 and c['delay'] in DELAYS, 'E2 sensor')
        require((c['pose']=='capture')==(f==1) and c['dynamic']==(f in (2,5)) and
                (p['upper_mass_kg']>4.5)==(f in (3,5,8)) and
                (sum(v!=0 for v in p['com_mm'])==int(f==4)) and
                bool(e)==(f in (1,2,4,5,8)),'wrong E2 combination')
        if e:
            require(e[0]['trigger'] in (('transfer','brake') if f==8 else
                                        ('travel','transfer','brake')),'push phase')
        require(len(boundary)==int(f==6) and len(set(map(_f32,mu)))==(4 if f==6 else 1),
                'foot friction')
        if f==6:
            b=boundary[0]
            other=b['after_friction']
            require(b['axis']==c['key'][0] and b['trigger']=='measured_foot_projection'
                    and b['distance_m']==(.42 if c['cmd'][0]else .29) and
                    len(other)==len(set(map(_f32,other)))==4 and
                    all(.744<=x<=.856 and _f32(x)!=_f32(y) for x,y in zip(other,mu)),
                    'friction boundary')
        require(len(set(gains))==(2 if f==7 else 1) and gains[:2]==gains[2:], 'side gains')
    if c['suite']=='E3':
        t = p['terrain']
        require(t.get('kind')==c['group'] and t['axis']==c['key'] and
                (t['amplitude_mm'] in (5,10,15) if c['group']=='undulation' else
                 abs(t['slope_deg']) in (1,2,3)), 'terrain')
        require(t['end_height_m']==terrain_height(t,5.,0.),'terrain not flat at completion')
    else:
        require(p['terrain']=={'kind':'flat'},'unexpected terrain')


def _validate_protocol(c):
    """Reject an invalid generator output before publishing its commitment."""
    suite, group, key = c['suite'], c['group'], c['key']
    n, v, switches = c['n'], velocity(key), []
    p = c['physical']
    if suite == 'E1' and group == 'T':
        k = c['switch'][0][0]
        solo = velocity(key[0])
        first, other = (v, solo) if c['reverse'] else (solo, v)
        require(k in range(210 + 24*c['draw'], 234 + 24*c['draw'], 2)
                and n == k + 380, 'change clock')
        v, switches = first, [[k, other], [k+180, first]]
    elif suite == 'E1' and group == 'flip':
        a, b = c['reversal']
        k = c['switch'][0][0]
        require(k in range(200, 241) and n == k + (420 if a == b else 200),
                'opposite command clock')
        switches = ([[k, [0., 0., 0.]], [k+220, velocity(b)]] if a == b
                    else [[k, velocity(b)]])
    elif suite == 'E1' and group == 'R':
        expected = dict(group=group, key=key, draw=c['draw'])
        _one(expected, None)
        require(all(c[k] == value for k, value in expected.items()), 'primitive settings')
    elif suite == 'E3':
        t = p['terrain']
        expected = dict(group=group, key=key, draw=c['draw'], cmd=v, physical={})
        index = t['amplitude_mm']//5-1 if group == 'undulation' else abs(t['slope_deg'])-1
        _three(expected, index)
        require(n == expected['n'] and t == expected['physical']['terrain'], 'terrain itinerary')
    elif suite == 'E4':
        expected = dict(cmd=v, key=key, group=group, events=[])
        _four(expected, Random(0), c['phase'])
        require(n == expected['n'] and c['nominal_release'] == expected['nominal_release'],
                'long command clock')
        v, switches = expected['cmd'], expected.get('switch', [])
    else:
        require(350 <= n <= (450 if group in ('H', 'P', 'X') else 396), 'trial clock')
        if group == 'V':
            expected = dict(cmd=v, group=group, key=key, draw=c['draw'])
            _one(expected, None)
            v = expected['cmd']
        if group == 'F':
            require(.93 + .028*c['draw'] <= c['mu'] <= .93 + .028*(c['draw']+1),
                    'friction stratum')
    require(c['cmd'] == v and c['switch'] == switches, 'wrong external command')
    require(c.get('independent_boot', False) == (group == 'boot'), 'missing fresh startup')
    if suite == 'E2':
        return
    expected = dict(physical=dict(upper_mass_kg=4.5, com_mm=[0., 0.]),
                    events=[], gain=1., pose='home', dynamic=False, delay=0, gyro_sigma=0.)
    if group in ('H', 'P', 'X'):
        expected.update(group=group, key=key, draw=0, domain=c['domain'])
        _one(expected, None)
        if expected['dynamic']:
            expected['events'].append(dict(type='arm', tick=0, end=n, path='home_capture_home'))
    if suite == 'E4' and group == '1':
        require(len(c['events']) == 1 and c['events'][0]['type'] == 'push' and
                c['events'][0]['trigger'] == 'middle', 'missing long run impulse')
        expected.pop('events')
    require(all(c[k] == value for k, value in expected.items() if k != 'physical')
            and all(p[k] == value for k, value in expected['physical'].items())
            and len(set(p['foot_friction'])) == len(set(p['leg_gain'])) == 1,
            'unexpected base parameters')


def validate(conditions, *, prior=()):
    """Check semantic structure separately from immutable opening verification."""
    slots = roster()
    _order(slots)
    require(type(conditions) is list and len(conditions)==414, 'missing new conditions')
    reserved = {coarse_signature(c) if isinstance(c,dict) else c for c in prior}
    indexed = {c['id']:c for c in conditions}
    require(len(indexed)==len(slots) and indexed.keys()=={s['id'] for s in slots}, 'slot identity')
    lag, surfaces = defaultdict(set), defaultdict(set)
    for slot in slots:
        c = indexed[slot['id']]
        require(all(encode(c[k])==encode(v) for k,v in slot.items()),'allocation changed')
        require(type(c['n'])is int and c['n']>0 and c['tail']==220 and
                len(c['cmd'])==3 and all(type(c[k])is int for k in ('seed','noise_seed')),
                'invalid clocks')
        require(c['windows']==_scoring(c) and all(0<=w['start']<w['end']<=c['n']+221
                for w in c['windows']), 'wrong score windows')
        require(all(c[k]==v for k,v in _hashes(c).items()),'different physics or command')
        _validate_physics(c)
        _validate_protocol(c)
        signature = coarse_signature(c)
        require(signature not in reserved,'prior or repeated physics')
        reserved.add(signature)
        if c['suite']=='E2':
            lag[c['key'],c['family']].add(c['delay'])
        if c['suite']=='E3':
            t = c['physical']['terrain']
            surfaces[c['key'],c['group']].add(abs(t.get('slope_deg',t.get('amplitude_mm'))))
        if c['suite']=='E4':
            require(type(c['phase']) is int and c['n']==c['nominal_release']+2*c['phase'],
                    'command phase')
    require(len(lag)==64 and all(v==set(DELAYS)for v in lag.values()),'delay rotation')
    require(all(v==({5,10,15} if group=='undulation' else {1,2,3})
                for (_,group),v in surfaces.items()),'terrain coverage')
    require({c['phase'] for c in conditions if c['suite']=='E4'}==set(range(24)), 'phase balance')
    pair = [c for c in conditions if c['group'] == 'R' and c['key'] in ('PA', 'PD')]
    require(all(pair[0][k] == pair[1][k] for k in ('seed', 'noise_seed', 'environment_hash')),
            'asymmetric fixed-foot initial conditions')
