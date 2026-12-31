"""Offline timing study on the existing certified rail path, with a fixed stop clock."""
from contextlib import contextmanager
from pathlib import Path
import numpy as np

if __name__ == '__main__':
    import elesim_sim.robot.go2 as go
    go.__path__.insert(0, str(Path(__file__).parent))


if __package__:
    from . import go2_robust_rail as rail
else:
    import go2_robust_rail as rail


STOP = 650
TAIL = 220
# The last reversed segment takes 90 ticks. Peaks at release and 120 ms later.
DELAYS = (0, 45, 57)


def target(case, k):
    delay = case.get('reverse_sweep_delay')
    if (type(delay) is not int or delay not in DELAYS or case.get('n') != STOP
            or case.get('tail') != TAIL or case.get('split') not in ('train', 'development')
            or 'rail_certificate' not in case or k < 0 or k != int(k)):
        raise ValueError('unregistered sweep timing')
    if k == 0:
        rail.arm_target(case, 0)
    return rail.trajectory(min(STOP, max(0, STOP + delay - k)))


def check(case):
    """Return target exposure only. Tracking, loading and balance require live physics."""
    delay = case['reverse_sweep_delay']
    q = np.stack([target(case, k) for k in range(STOP + TAIL)])
    forward = np.stack([rail.trajectory(k) for k in range(STOP+1)])
    np.testing.assert_array_equal(q[delay:delay+STOP+1], forward[::-1])
    home = np.array(rail.domains.HOME)
    np.testing.assert_array_equal(q[STOP+delay:], np.tile(home, (TAIL-delay, 1)))
    speed = np.abs(np.diff(q, axis=0))/.01
    ref = np.abs(np.diff(forward, axis=0))/.01
    np.testing.assert_array_equal(speed.max(axis=0), ref.max(axis=0))
    return dict(delay=delay, remaining_ticks=TAIL-delay,
                linear_after_stop_mm=float(np.ptp(q[STOP:, 0])*1000),
                roll_after_stop_deg=float(np.degrees(np.ptp(q[STOP:, 1]))),
                linear_speed_at_stop_mm_s=float(speed[STOP-1, 0]*1000))


@contextmanager
def active():
    with rail.active():
        rail.domains.arm_target = target
        try:
            yield
        finally:
            rail.domains.arm_target = rail.arm_target


if __name__ == '__main__':
    import argparse
    import json
    import runpy

    parser = argparse.ArgumentParser()
    parser.add_argument('--plan', required=True, type=Path)
    parser.add_argument('--boot', required=True, action='store_true')
    args = parser.parse_args()
    for case in json.loads(args.plan.read_text()):
        if case['split'] != 'development' or 'evidence' in case:
            raise ValueError('public development only')
        check(case)
    with active():
        runpy.run_module('go2_compound_trial', run_name='__main__')
