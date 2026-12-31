"""Train deceleration and second landing at two opposing support phases."""
from copy import deepcopy
from random import Random

from .go2_robust_context_plan import _anchors, _case
from .go2_robust_crossed_plan import MIRRORS, FAMILIES
from .go2_robust_varied_plan import _physical
from .go2_robust_brake_refit import BUDGET, SEEDS, jobs
from ..analysis.go2_robust_acceptance_registry import read, require, checked_path
from ..analysis.go2_robust_compare import matched_pair

PINS = {
    "xc01": "4e2de20182a1dd61a8bb082834784dcf3aa4a678c17922cf7e7b401428f02b01",
    "xc02": "62d94e39f551b7dadeae978d34c3cb2a8664e7140b159216268d12d9c822e833",
    "xc03": "6987ad1ebd55e1caf0a0c778e1714e707b7002c3e691be04980948ac1c14be65",
    "xc04": "cbd9dcb858a11687615065b4dcac22795be0e95aa8eb6ca31304529accdbcdf6",
}


def draws(seed, reserve):
    """XR training load autocorrelation minima were near 24 and 28 physics ticks."""
    branch = SEEDS.index(seed)
    rng = Random(8342000+seed+100*int(reserve))
    cells = []
    for group, mirror in enumerate(MIRRORS):
        gap = 24 if group == 0 else 28
        offsets = [-7, -5, -3, -1, 1, 3, 6, 8]
        rng.shuffle(offsets)
        for i, family in enumerate(FAMILIES):
            for action in (3, 4):
                key = mirror[(i+action+group+branch+int(reserve)) % 2]
                n = 374-gap//2+offsets.pop()
                cells.append((key, family, action, n, gap, rng.randrange(10**8),
                              rng.randrange(10**8), rng.choice([10, 20, 'dynamic']),
                              rng.choice(['travel', 'transfer', 'brake'])))
    rng.shuffle(cells)
    return cells


def schedule(seed, randomized, initial, cert, reports):
    rows = []
    tag = ('dr-' if randomized else 'nominal-')+str(seed)
    for reserve in (False, True):
        for key, family, action, start, gap, world, noise, delay, trigger in draws(seed, reserve):
            shared_draw = 1000*seed+800+len(rows)//2
            for shift in (0, 1):
                slot = len(rows)//2
                base = _case(dict(n=start+gap*shift, seed=world), key, False, noise)
                spec = dict(mode='context', path='/trial/plans/initial.npz', sha256=initial,
                            noise=shared_draw, explore=action, occurrence=int(action == 4))
                base.update(robust=spec, film=False, branch=tag, train_block=0, train_slot=slot,
                            train_budget=BUDGET, train_reserve=reserve, xc_reports=reports)
                # Draw the same plant and disturbance for both phase offsets.
                # Only the intervention identifier must differ between pairs.
                c = _physical(base, cert, randomized, family, delay, trigger)
                for sign in (1, -1):
                    name = f'{tag}-phase-p{slot}-s{int(sign>0)}'
                    rows.append(deepcopy(dict(c, name=name, robust=dict(
                        spec, noise=shared_draw+shift, sign=sign))))
    require(sum(c['n']+c['tail'] for c in rows if not c['train_reserve']) == BUDGET,
            'unmatched phase budget')
    return rows


def registered(root, seed):
    parents = jobs(seed, 'xc')
    pins = {p: PINS[p] for p in parents}
    records = [read(checked_path(root/p, 'checks/training.json', pins[p])) for p in parents]
    require(matched_pair(*records) == seed, 'different walk fits')
    cert = _anchors(root)['N-random-X2-DE']['arm_certificate']
    plans = []
    for p, record in zip(parents, records, strict=True):
        s = record['stats']
        require(s['steps'] == 170928 and s['updates'] == s['update_opportunities'] == 2,
                'wrong prior budget')
        checked_path(root/p, 'results/'+record['role']+'-v2.npz', s['actor'])
        plans.append(schedule(seed, s['randomized'], s['actor'], cert, pins))
    return plans, records
