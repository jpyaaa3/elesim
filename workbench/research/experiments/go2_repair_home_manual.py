"""Measured Home teleop at the Sim input boundary, no reset inside a sequence.

The entry point runs in the same staged image as go2_repair_transfer.py. Only
the key schedule and its one-shot neutral differ from the compound experiment.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np

if __package__:
    from .go2_repair_transfer import Bench, PATHS, TIMES
    from .go2_repair_home_landing import DiagonalTransfer
else:
    from go2_repair_transfer import Bench, PATHS, TIMES
    from go2_repair_home_landing import DiagonalTransfer

# UI shift carries an explicit source and three stationary velocity fields.
INTENT = {
    'W': ('forward', [.8, 0., 0.]), 'S': ('backward', [-.8, 0., 0.]),
    'WA': ('forward_left', [.8, .35, 0.]), 'WD': ('forward_right', [.8, -.35, 0.]),
    'PW': ('shift_forward', [0., 0., 0.]), 'PS': ('shift_backward', [0., 0., 0.]),
    'PA': ('shift_left', [0., 0., 0.]), 'PD': ('shift_right', [0., 0., 0.]),
    'Stand': ('brake', [0., 0., 0.]),
}
RESERVED = {'chain': ['WD', 'Stand', 'WA'], 'short_s': .75, 'long_s': 16., 'shift_s': 5.}
DEV = {'chain': ['WA', 'Stand', 'WD'], 'short_s': .90, 'long_s': 14.4, 'shift_s': 4.}


def profiles(novel=None):
    if novel is not None and novel != RESERVED:
        raise ValueError('manual schedule differs from registered commands')
    spec = DEV if novel is None else novel
    groups = {f'{key}-{kind}': [(key, round(spec[kind+'_s']*100))]
              for kind in ('short', 'long') for key in ('W', 'S')}
    groups.update({key: [(key, round(spec['shift_s']*100))] for key in ('PW', 'PS', 'PA', 'PD')})
    groups['chain'] = [(spec['chain'][i], 350) for i in (0, 2)]
    return groups


class Request:
    """Sim-side snapshots. The last zero packet persists during a valid lease."""
    def __init__(self):
        self.sequence = 0
        self.previous = None

    def receive(self, key, age):
        if key != self.previous or key != 'Stand' and age % 5 == 0:
            self.sequence += 1
        self.previous = key
        request, vector = INTENT[key]
        return self.sequence, request, np.asarray(vector)


class MeasuredSequence:
    """Start the second leg only after measured Stand, with the same live plant."""
    def __init__(self, segments, tail=320):
        self.segments = segments
        self.tail = tail
        self.index = 0
        self.start = 0
        self.quiet = 0
        self.trace = []
        self.fault = ''

    def next(self, tick, in_stand, adopted):
        key, duration = self.segments[self.index]
        age = tick-self.start
        if age < duration:
            if age == 0:
                self.trace.append((tick, key))
            return key, age
        brake = age-duration
        if brake == 0:
            self.trace.append((tick, 'Stand'))
        self.quiet = self.quiet+1 if in_stand else 0
        if self.index+1 < len(self.segments) and brake >= 220 and self.quiet >= 101 and adopted:
            self.index += 1
            self.start = tick
            self.quiet = 0
            return self.next(tick, in_stand, adopted)
        if brake >= self.tail:
            if self.index+1 < len(self.segments):
                self.fault = 'no Stand between directions'
            return None, 0
        return 'Stand', brake


def widen_first_pair(brake, sample, ratio):
    """Recover the measured lateral deficit while the first pair is airborne."""
    if not 0. <= ratio <= .25:
        raise ValueError('invalid fraction of nominal Stand width')
    if not ratio or brake.impulse.geometry is None:
        return np.zeros(4)
    local = sample.rot.apply(sample.feet[0]-sample.pos[0])
    side = np.array([1.,-1.,1.,-1.])
    # The two toes retain opposite, equal offsets. This preserves the
    # center of the pair and only affects the first diagonal's landing.
    deficit = ((brake.ref['feet'][:,1]-local[:,1])*side)[brake.first[0]].mean()
    desired = brake.first[0]*side*np.clip(deficit*ratio,0.,.012)
    return _adjust_pair(brake, 1, desired)


def _adjust_pair(brake, axis, desired):
    original = brake.impulse.geometry[0,:,axis]
    # Use a common scale so neither side saturates first.
    room = np.clip(.032-np.abs(original)*.008,0.,.032)
    factor = np.divide(room,abs(desired),out=np.ones(4),where=abs(desired)>0.).min()
    adjustment = desired*min(1.,factor)
    original += adjustment/.008
    return adjustment


def catch_first_pair(brake, sample, ratio):
    """Reserve longitudinal room for residual travel of the airborne pair."""
    if not 0. <= ratio <= .25:
        raise ValueError('invalid longitudinal capture fraction')
    if not ratio or brake.impulse.geometry is None:
        return np.zeros(4)
    local = sample.rot.apply(sample.feet[0]-sample.pos[0])
    speed = float(sample.rot.apply(sample.world_velocity)[0,0])
    travel = max(0.,speed)**2/(2.*.4*9.81)
    along = brake.first[0]*np.array([1.,1.,-1.,-1.])
    space = (local[:,0]-brake.ref['feet'][:,0])@along
    desired = along*np.clip((travel-space)*ratio,0.,.008)
    return _adjust_pair(brake, 0, desired)


def connect(gait, settings, spread=0., capture=False):
    """Install the same contact correction as the R trial at actual release."""
    if not settings and not spread:
        return None
    # Dispatch inside the real policy advance, after gate and phase changes.
    original = gait.advance
    owner = adapter = None

    def advance(s):
        nonlocal owner, adapter
        if spread and gait.phase == 'brake' and gait.mode == 'forward' and gait.manual_straight():
            tick = gait.tick-round(gait.stop*100)
            brake = gait.policy.brake
            result = original(s)
            if tick == round(100*brake.params[0,0]):
                # At normalized phase zero neither pair has begun to swing.
                gait.measured_spread = widen_first_pair(brake, s, spread)
                if capture:
                    gait.measured_capture = catch_first_pair(brake, s, spread)
            return result
        if not settings or gait.phase != 'brake' or gait.mode not in ('forward_left', 'forward_right'):
            return original(s)
        if gait.policy is not owner:
            owner = gait.policy
            adapter = DiagonalTransfer(owner.brake, settings)
        tick = gait.tick-round(gait.stop*100)
        adapter.before(tick, s)
        original(s)
        adapter.after(tick)

    gait.advance = advance
    return original


def prepare_readers(bench):
    """Pay the one-off kernel and actor setup cost before accepting commands.

    Only dummy policy inputs and read-only static snapshots are used. No solver
    submission, physics step, writer call or retained action is permitted.
    """
    if getattr(bench, 'manual_prepared', False):
        return {}
    start = perf_counter()
    from elesim_sim.robot.go2.home_gait.diagonal import BrakeFeedback
    gait, audit = bench.gait, bench.audit
    counts = dict(audit.counts)
    written = audit.writes
    def snapshot():
        return np.concatenate([np.asarray(v).ravel() for v in (
            bench.ab.array(bench.robot.get_qpos()), bench.ab.array(bench.robot.get_dofs_velocity()),
            gait.frames, gait.action)])
    initial = snapshot()
    probe = BrakeFeedback(gait, bench.observer.sample())
    before = perf_counter()
    jac = [probe.jacobian(foot) for foot in gait.feet]
    jac_done = perf_counter()
    matrix = [probe.mass_matrix(), probe.full_velocity(), probe.foot_velocity()]
    inertia_done = perf_counter()
    torch = gait.torch
    with torch.inference_mode():
        h = torch.from_numpy(np.zeros_like(gait.frames))
        context = torch.from_numpy(np.zeros((1,45), np.float32))
        for _ in range(3):
            latent = gait.diagonal_actor.student_encoder(h.flatten(1))
            action = gait.diagonal_actor.actor(torch.cat((latent,h[:,-1]),dim=1))
        diagonal_done = perf_counter()
        for _ in range(3):
            shift = gait.planted_actor(h, context)
    if not all(np.isfinite(x).all() for x in (*jac,*matrix,action.numpy(),shift.numpy())):
        raise ValueError('non-finite preparation')
    np.testing.assert_array_equal(snapshot(), initial)
    if counts != audit.counts or written != audit.writes:
        raise RuntimeError('unexpected solver or motor use during preparation')
    bench.manual_prepared = True
    end = perf_counter()
    result = dict(total=1000*(end-start), jacobian=1000*(jac_done-before),
                  dynamics=1000*(inertia_done-jac_done), actor=1000*(diagonal_done-inertia_done),
                  planted_and_check=1000*(end-diagonal_done))
    print('MANUAL_PREPARE_MS', json.dumps(result), flush=True)
    return result


def run(bench, case, dest):
    # The span-only ablation uses original observations and the original
    # transfer controller. It must not silently acquire the shared reader.
    bench.reset(dict(case, path='mixed') if case['path'] == 'span' else case)
    prepared = prepare_readers(bench) if case.get('prepare') else {}
    gait, driver = bench.gait, bench.driver
    meter, audit = bench.meter, bench.audit
    mpc, controller = bench.mpc, bench.c
    request = Request()
    chain = MeasuredSequence(case['segments'])
    gait.measured_spread = np.zeros(4)
    gait.measured_capture = np.zeros(4)
    original = connect(gait, case['diagonal'], case.get('spread', 0.), case.get('capture',False))
    rows, samples, writers, timings, owners = [], [], [], [], []
    phases, stages, modes, reasons = [], [], [], []
    pos, quat = [], []
    fault = previous = ''
    begin = perf_counter()
    while True:
        tick = len(rows)
        bench.mover.control_4dof(*bench.home)
        s = bench.observer.sample()
        if case['film'] and tick % 4 == 0:
            pos.append(bench.ab.array(bench.robot.get_links_pos()).reshape(-1, 3).copy())
            quat.append(bench.ab.array(bench.robot.get_links_quat()).reshape(-1, 4).copy())
        stage = mpc.locomotion_stage
        stand = bench.observer.in_stand(s)
        key, age = chain.next(tick, stand, stage == 'stand' and gait.phase in ('idle', 'mpc'))
        seq, mode, u = request.receive(key or 'Stand', age)
        rows.append(np.r_[tick, s.pos[0], np.rad2deg(s.rpy[0]), int(controller._walking_recovery),
                          int(controller._brake_step is not None), int(stand), s.loads[0],
                          s.world_velocity[0], s.omega[0], s.q[0], s.dq[0], s.feet.ravel(), u])
        phases.append(gait.phase)
        stages.append(stage)
        modes.append(gait.mode or '')
        if gait.reason != previous:
            previous = gait.reason
            reasons.append((tick, previous))
        fault = str(driver.fault or mpc.fault_reason or chain.fault or '')
        if not fault and (s.pos[0, 2] < .20 or abs(s.rpy[0, :2]).max() > .55):
            fault = 'body_envelope'
        if fault or not key:
            break
        audit.begin(tick)
        meter.reset()
        start = perf_counter()
        driver.vector, _ = driver.intent.receive(seq, u)
        if not np.array_equal(driver.vector, u):
            raise ValueError('stale teleop command')
        gait.receive(mode, seq, 'teleop-'+mode)
        bench.control.set_intent(mpc, np.zeros(3) if driver.armed else driver.vector)
        sent = perf_counter()
        driver.step(audit)
        controlled = perf_counter()
        bench.scene.step()
        stepped = perf_counter()
        mpc.capture_physics_contacts()
        captured = perf_counter()
        bench.observer.capture_loads()
        timings.append([controlled-start, captured-stepped, stepped-controlled, meter.infer,
                        audit.solve_time, audit.write_time, meter.enter, meter.exit, sent-start])
        writers.append([audit.writes, int(audit.kind == 'position'), *audit.counts.values(), *audit.output])
        owners.append(audit.record())
        samples.append([seq, gait.packet_age, gait.entry_ticks, gait.tick, int(gait.loaded_stand_target
                        is not None), meter.calls, bench.accepts, bench.failures, int(driver.armed)])
        if audit.writes != 1 or audit.owner not in (1, 2, 3):
            fault = f'{audit.writes} motor writes, owner {audit.owner} at tick {tick}'
            break
    if original is not None:
        gait.advance = original
    duration = perf_counter()-begin
    tmp = dest.with_suffix('.partial')
    with tmp.open('wb') as f:
        np.savez_compressed(f, rows=rows, source=owners, write=writers, timing_names=TIMES,
                timing_ms=np.asarray(timings)*1000, stage=stages, phase=phases, mode=modes,
                sample=samples, case=json.dumps(case), reasons=json.dumps(reasons),
                requests=json.dumps(chain.trace), fault=fault, arm0=bench.arm0, mu=bench.mu,
                pins=json.dumps(bench.pins, sort_keys=True), stand=bench.stand, wall=duration,
                pos=pos, quat=quat, measured_spread=gait.measured_spread, prepare_ms=json.dumps(prepared),
                measured_capture=gait.measured_capture,
                **{'r_ref_'+k: gait.ref[k] for k in ('body','feet','joints','rpy')})
    tmp.replace(dest)
    print('MANUAL_RESULT', dest.stem, tick, 'elapsed', round(duration, 3), fault,
          'first moves', [(i, modes[i]) for i in range(1, len(phases))
                          if phases[i] == 'travel' and phases[i-1] != 'travel'],
          'stand100', len(rows) >= 100 and np.array(rows)[-100:, 9].all(), stages[-1],
          'requests', chain.trace, reasons, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--paths', nargs='+', default=['mixed'], choices=['span']+[p for p in PATHS if p != 'mpc'])
    parser.add_argument('--film', action='store_true')
    parser.add_argument('--diagonal', type=float, nargs='+')
    parser.add_argument('--spread', type=float, default=0.)
    parser.add_argument('--capture', action='store_true',
                        help='apply the spread fraction to deficient fore-aft span too')
    parser.add_argument('--prepare', action='store_true',
                        help='prepare actors and dynamics once, report cold cost separately')
    parser.add_argument('--forward-power',type=float,
                        help='same forward transition fallback as the compound transfer trials')
    parser.add_argument('--backward-power',type=float)
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--novel', type=Path)
    group.add_argument('--profiles', nargs='+', choices=profiles())
    args = parser.parse_args()
    if args.diagonal and len(args.diagonal) not in (3, 4, 5, 6):
        parser.error('expected three to six diagonal control settings')
    if not 0. <= args.spread <= .25 or args.spread and set(args.paths) == {'mixed'}:
        parser.error('use --paths span or the repaired transfer path for a spread correction')
    if ('span' in args.paths or args.capture) and not args.spread:
        parser.error('--paths span and --capture need --spread')
    if any(p is not None and not 1. <= p <= 6. for p in (args.forward_power,args.backward_power)):
        parser.error('transition powers must be in [1,6]')
    tests = profiles(json.loads(args.novel.read_text())['manual'] if args.novel else None)
    args.out.mkdir(exist_ok=True, parents=True)
    bench = Bench()
    for filename in (__file__, 'go2_repair_home_landing.py', 'go2_repair_transfer.py',
                     'home_gait/planted.py', 'home_gait/planted.pt', 'home_gait/diagonal_brake.npz'):
        p = (Path(__file__).parent/filename).resolve()
        bench.pins[str(p)] = sha256(p.read_bytes()).hexdigest()
    for name in args.profiles or tests:
        for path in args.paths:
            case = dict(profile=name, path=path, seed=1214005 if args.novel else 1214001,
                        novel=bool(args.novel), film=args.film, mu=1., segments=tests[name],
                        brake='transfer', diagonal=args.diagonal if path != 'mixed' else None)
            if args.spread and path != 'mixed':
                case['spread'] = args.spread
                if args.capture:
                    case['capture'] = True
            if args.prepare:
                case['prepare'] = True
            direction = tests[name][0][0][0]
            power = {'W':args.forward_power,'S':args.backward_power}.get(direction)
            if path not in ('mixed','span') and power is not None:
                case['brake'] = dict(mode='transfer',power=power)
            dest = args.out/f"manual-{'novel' if args.novel else 'dev'}-{name}-{path}.npz"
            if dest.exists():
                with np.load(dest, allow_pickle=False) as z:
                    if (json.loads(str(z['pins'])) != bench.pins or
                            json.loads(str(z['case'])) != json.loads(json.dumps(case))):
                        raise ValueError(f'Existing data differ at {dest}')
                continue
            run(bench, case, dest)


if __name__ == '__main__':
    main()
