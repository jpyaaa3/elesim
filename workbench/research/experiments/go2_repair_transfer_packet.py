"""Offline, paired MPPI first-tick study using only current sensor packets.

The command shaper starts a live turn at its existing forward speed and
zero yaw. Its *body-frame* quadrature kernels depend only on the command,
nominal gait and shaper settings. World geometry, support, joint limits,
CCRBA, payload, optimizer input and actual motion remain per-tick.
"""
import argparse
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.spatial.transform import Rotation

if __package__:
    from .go2_repair_transfer import PROFILES, cases
    from .go2_repair_transfer_fast import Paired, bind, validate_pair
else:
    from go2_repair_transfer import PROFILES, cases
    from go2_repair_transfer_fast import Paired, bind, validate_pair


class Motion:
    """Factor only the command-dependent terms out of touchdown prediction."""

    def __init__(self, shaper, nominal, times, stance, scale):
        self.command = cmd = np.array([shaper.current.vx, shaper.current.vy, 0.])
        self.times = times
        self.end = times+(stance+.06)
        travel, angles = shaper.preview_planar_motion(
            np.concatenate((times, times+.5*stance, self.end)))
        landing, mid, end = np.split(travel, 3)
        self.placements = Rotation.from_euler('z', angles[4:8]).apply(nominal)
        self.placements[:, :2] += scale*(mid-landing)
        self.travel = np.c_[landing-times[:, None]*cmd[:2], np.zeros(4)]
        self.finish = np.c_[end-self.end[:, None]*cmd[:2], np.zeros(4)]
        # Keep the original operation order. times+(stance+.06) differs
        # from (times+stance)+.06 by one ULP for some rates.
        heading = shaper.preview_yaw_displacement(np.r_[times, times+stance+.06]).reshape(2, 4).T
        self.s = np.sin(heading)[..., None]
        self.c = np.cos(heading)[..., None]

    def apply(self, base, yaw, velocity, rotation, height):
        from elesim_sim.robot.go2.pympc_controller import touchdown_candidates_world, _GROUND_FOOT_HEIGHT_M
        correction = self.travel @ yaw.T
        candidates = touchdown_candidates_world(base, self.placements, yaw_rotation=yaw,
            velocity_world=velocity, desired_velocity_world=yaw @ self.command,
            remaining_swing_s=self.times, travel_correction_world=correction[:, :2])
        candidates[:, 2] = _GROUND_FOOT_HEIGHT_M
        measured = yaw.T @ velocity
        forecast = yaw @ np.where(np.abs(self.command) > np.abs(measured), self.command, measured)
        forecast[2] = 0.
        landing = base+self.times[:, None]*forecast+correction
        end = base+self.end[:, None]*forecast+self.finish @ yaw.T
        landing[:, 2] = end[:, 2] = max(float(base[2]), float(height))
        rotations = np.stack((self.c*rotation[0]-self.s*rotation[1],
                              self.s*rotation[0]+self.c*rotation[1],
                              np.broadcast_to(rotation[2], (4, 2, 3))), axis=-2)
        return candidates, np.stack((landing, end), axis=1), rotations


def command_key(shaper):
    return (shaper.current, shaper.target, shaper.linear_accel_mps2, shaper.yaw_accel_radps2)


class Preview:
    def __init__(self, c, tick):
        from elesim_sim.robot.go2.locomotion.types import Go2Command
        self.c, self.tick = c, tick
        self.hit = []
        self.nominal = c._nominal_foot_offsets_body.copy()
        self.stance = c._config.gait_duty/c._config.gait_hz
        self.scale = float(c._config.foot_placement_scale)
        duration = (1.-c._config.gait_duty)/c._config.gait_hz
        self.kernels = {}
        for vx in (-.8, .8):
            for yaw in (-.8, .8):
                shaper = replace(c._command_shaper, current=Go2Command(vx=vx),
                                 target=Go2Command(vx=vx, yaw_rate=yaw))
                shaper.update(c._dt)
                for times in ((0., duration, duration, 0.), (duration, 0., 0., duration)):
                    self.kernels[command_key(shaper), times] = Motion(
                        shaper, self.nominal, np.array(times), self.stance, self.scale)

    def predict(self, original):
        def run(base, yaw, velocity, desired, cmd, yaw_rate, remaining, stance,
                *, base_rotation=None, com_forward=0.):
            c = self.c
            if (c._step_i == 0 and c._entry_effort is not None and not c._contact_gait.blocked
                    and not c._walking_recovery and not c._settling and stance == self.stance
                    and c._config.foot_placement_scale == self.scale
                    and c._command_shaper.current.yaw_rate == yaw_rate
                    and not (com_forward > 0. and c._loaded_footprint_scale(cmd[0]))
                    and np.shape(remaining) == (4,) and np.array_equal(c._nominal_foot_offsets_body,
                                                                       self.nominal)):
                kernel = self.kernels.get((command_key(c._command_shaper), tuple(remaining)))
                if kernel is not None and np.array_equal(kernel.command, cmd):
                    self.hit.append(self.tick())
                    return kernel.apply(base, yaw, velocity, yaw if base_rotation is None else base_rotation,
                                        c._config.z_pos_des_m)
            return original(base, yaw, velocity, desired, cmd, yaw_rate, remaining, stance,
                            base_rotation=base_rotation, com_forward=com_forward)
        return run


class SnapshotAudit:
    """Record packet identity without caching any packet or manufacturing reads."""

    def __init__(self, tick):
        self.tick = tick
        self.reads = {}
        self.sampled = {}
        self.payload = {}
        self.identity = None

    def read(self, method):
        def run():
            state = method()
            k = self.tick()
            self.reads[k] = self.reads.get(k, 0)+1
            self.identity = k, id(state)
            return state
        return run

    def watch(self, counter):
        def wrapper(method):
            def run(*args, **kwargs):
                k = self.tick()
                snapshot = kwargs.get('snapshot', args[0] if args else None)
                ok = snapshot is not None and self.identity == (k, id(snapshot))
                counter[k] = counter.get(k, 0)+1 if ok and counter.get(k, 0) >= 0 else -1
                return method(*args, **kwargs)
            return run
        return wrapper

    def check(self, first):
        rows = {int(k): [x.get(k, 0) for x in (self.reads, self.sampled, self.payload)] for k in first}
        if any(read != 1 or sampled != 1 or payload <= 0 for read, sampled, payload in rows.values()):
            raise RuntimeError(f'MPPI reentry did not consume a single measured packet: {rows}')
        return rows


class PacketBench(Paired):
    def __init__(self):
        super().__init__()
        from elesim_sim.robot.go2.locomotion import command
        for name in (__file__, command.__file__):
            p = Path(name).resolve()
            self.pins[str(p)] = sha256(p.read_bytes()).hexdigest()

    def reset(self, case):
        super().reset(dict(case, path='prepared'))
        c, tick = self.c, lambda: self.audit.tick
        clock = perf_counter()
        self.preview = None
        if case['path'] == 'packet':
            self.preview = Preview(c, tick)
            bind(self.scope, c, '_predict_touchdowns', self.preview.predict)
        self.precompute_ms = 1.e3*(perf_counter()-clock)
        bind(self.scope, c, '_predict_touchdowns', self.timers.watch('prediction_actual'))
        self.monitor = audit = SnapshotAudit(tick)
        bind(self.scope, c._state_reader, 'read', audit.read)
        bind(self.scope, c, '_sample', audit.watch(audit.sampled))
        bind(self.scope, c._payload, 'measure', audit.watch(audit.payload))

    def run(self, case, dest):
        super().run(case, dest)
        with np.load(dest, allow_pickle=False) as trial:
            owners = trial['source'][:case['n'], 0]
        first = np.flatnonzero((owners[1:] == 1) & (owners[:-1] == 2))+1
        reads = self.monitor.check(first)
        hits = self.preview.hit if self.preview is not None else []
        if set(hits)-set(first):
            raise ValueError('Optimizer became active outside a fresh handover')
        print('TRANSFER_PACKET', json.dumps(dict(name=case['name'], ready_ms=self.precompute_ms,
              first=reads, hits=hits)), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--keys', choices=['WQ', 'SE'], nargs='+')
    parser.add_argument('--seeds', type=int, nargs='+')
    parser.add_argument('--profiles', choices=PROFILES, nargs='+', default=['four'])
    parser.set_defaults(paths=['prepared', 'packet'], forward_power=4.5, brake='transfer', film=False,
                        stress=None, novel=None)
    args = parser.parse_args()
    plans = list(cases(args))
    args.out.mkdir(parents=True, exist_ok=True)
    bench = PacketBench()
    for i, case in enumerate(plans):
        dest = args.out/(case['name']+'.npz')
        if dest.exists():
            raise FileExistsError(f'Use a new paired run folder to retain a complete profile: {dest}')
        bench.run(case, dest)
        if i % 2:
            first = args.out/(plans[i-1]['name']+'.npz')
            error = validate_pair(first, dest)
            print('TRANSFER_PARITY', first.stem, dest.stem, error or 'exact', flush=True)
            if error:
                raise RuntimeError(f'Output mismatch {error}')


if __name__ == '__main__':
    main()
