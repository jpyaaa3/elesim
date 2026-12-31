"""Compare measured stance reach vetoes on the unchanged forced-transfer bench.

A fresh MPPI owner schedules a full swing of the other diagonal, even if
CTS has already travelled most of the way along the current stance. No
predicted foot placement or joint angle is ever written to the plant.
"""
import argparse
from contextlib import ExitStack
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

if __package__:
    from .go2_repair_transfer import Bench, PROFILES, STRESS, cases
    from .go2_repair_transfer_fast import bind
else:
    from go2_repair_transfer import Bench, PROFILES, STRESS, cases
    from go2_repair_transfer_fast import bind


PATHS = ('reach', 'reserve')


def project(sample, cmd, cfg, duration):
    """Project fixed feet through one swing and the measured-contact window."""
    rot = sample.rot[0]
    r = rot.apply(sample.feet[0]-sample.pos[0])
    vx = min(cmd.vx, rot.apply(sample.world_velocity[0])[0])
    # take_running_gait resets to straight at cmd.vx, then rate-limits yaw.
    accel = cfg.command_yaw_accel_radps2
    ramp = min(duration, abs(cmd.yaw_rate)/accel)
    angle = np.sign(cmd.yaw_rate)*accel*ramp*(duration-.5*ramp)
    c, s = np.cos(angle), np.sin(angle)
    r[:, 0] -= duration*vx
    r[:, :2] = r[:, :2] @ np.array([[c, -s], [s, c]])
    r[:, 2] = np.minimum(r[:, 2], .022-cfg.z_pos_des_m)
    return r


def supported(history):
    for pair in ([0, 3], [1, 2]):
        if (len(history) == 4 and history[-1][pair].sum() > .7*history[-1].sum()
                and all(np.all(force[pair] > 5.) for force in history)):
            return pair
    return None


def veto(pair, sample, cmd, controller, path):
    from elesim_sim.robot.go2.foot_workspace import foot_angles_body
    cfg = controller._config
    swing = (1.-cfg.gait_duty)/cfg.gait_hz
    future = project(sample, cmd, cfg, swing+.04)
    outside = pair[0] == (0 if cmd.yaw_rate < 0 else 1)
    for i in pair:
        angles = foot_angles_body(i, future[i])
        if angles is None:
            return 'geometry'
        # On the outside pair, reserve keeps the earlier catch support
        # preference unless geometric extension will exhaust both links.
        # Native current-state admission, IK bounds and limits still apply.
        if path == 'reach' or not outside:
            if np.any(angles < controller._foot_lower[i]) or np.any(angles > controller._foot_upper[i]):
                return 'workspace'
    return ''


class Reach:
    def __init__(self, controller, gait, tick, path):
        if path not in PATHS:
            raise ValueError('invalid reach path')
        self.controller, self.gait, self.tick, self.path = controller, gait, tick, path
        self.decisions = []

    def take(self, original):
        def admit(history, sample, torque, cmd):
            if cmd.vx >= 0:
                return original(history, sample, torque, cmd)
            pair = supported(history)
            if pair is None:
                # Leave noisy contacts to the native admission check.
                return original(history, sample, torque, cmd)
            reason = veto(pair, sample, cmd, self.controller, self.path)
            if reason:
                self.gait.transfer.deferred += 1
                result = False
            else:
                result = original(history, sample, torque, cmd)
            self.decisions.append((self.tick(), pair, reason or ('take' if result else 'native')))
            return result
        return admit

    def receive(self, original):
        def request(mode, *args, **kw):
            gait = self.gait
            if (gait.phase == 'mpc' and gait.transfer.wait and gait.request != mode
                    and gait.request in ('forward', 'backward')):
                # The cancelled request never owned the legs. Its predicted
                # actions are not physical history for a later new request.
                gait.frames.fill(0.)
                gait.action.fill(0.)
            return original(mode, *args, **kw)
        return request


class ReachBench(Bench):
    def __init__(self):
        super().__init__()
        from elesim_sim.robot.go2 import foot_workspace
        for name in (__file__, bind.__code__.co_filename, foot_workspace.__file__):
            p = Path(name).resolve()
            self.pins[str(p)] = sha256(p.read_bytes()).hexdigest()

    def reset(self, case):
        super().reset(dict(case, path='catch'))
        if self.driver.release.stepper is None:
            raise RuntimeError('catch release was not initialized')
        # Preserve the catch brake. Replace just its outside-only exit
        # preference with either diagonal subject to the projected reach.
        self.gait.style = 'loaded'
        self.check = Reach(self.c, self.gait, lambda: self.audit.tick, case['path'])
        bind(self.scope, self.c, 'take_running_gait', self.check.take)
        bind(self.scope, self.gait, 'receive', self.check.receive)

    def run(self, case, dest):
        with ExitStack() as self.scope:
            super().run(case, dest)
        print('TRANSFER_REACH', case['name'], json.dumps(self.check.decisions), flush=True)


def plans(args):
    base = argparse.Namespace(**vars(args))
    base.paths = ['catch']
    for i, case in enumerate(cases(base)):
        for path in args.paths[::1 if i % 2 == 0 else -1]:
            yield dict(case, name=case['name'].removesuffix('catch')+path, path=path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--paths', nargs='+', choices=PATHS, default=['reach'])
    parser.add_argument('--profiles', nargs='+', choices=PROFILES)
    parser.add_argument('--keys', nargs='+', choices=['WQ', 'SE'])
    parser.add_argument('--seeds', nargs='+', type=int)
    parser.add_argument('--film', action='store_true')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--novel', type=Path)
    mode.add_argument('--stress', nargs='+', choices=STRESS)
    parser.set_defaults(brake='transfer', forward_power=4.5, backward_power=None)
    args = parser.parse_args()
    scheduled = list(plans(args))
    args.out.mkdir(parents=True, exist_ok=True)
    bench = ReachBench()
    for case in scheduled:
        dest = args.out/(case['name']+'.npz')
        if dest.exists():
            with np.load(dest, allow_pickle=False) as previous:
                if (json.loads(str(previous['pins'])) != bench.pins
                        or json.loads(str(previous['case'])) != case):
                    raise ValueError(f'Incompatible output: {dest}')
            continue
        bench.run(case, dest)


if __name__ == '__main__':
    main()
