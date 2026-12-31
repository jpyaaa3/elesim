"""Localize yaw loss in the paired public handover archives, in physics ticks."""
from argparse import ArgumentParser
from pathlib import Path
import json

import numpy as np
from elesim_sim.robot.go2.locomotion.command import Go2Command, Go2CommandShaper
from .go2_repair_transfer import load, segments
from .go2_robust_acceptance_registry import fingerprint, require


def ramp(target, count, initial=0.):
    """Isolate the configured limiter. Not an observation or a plant bound."""
    shape = Go2CommandShaper(yaw_accel_radps2=3.)
    shape.current = Go2Command(yaw_rate=initial)
    shape.set_target(Go2Command(yaw_rate=target))
    return np.array([shape.update(.01).yaw_rate for _ in range(count)])


def budget(a, start, stop):
    # Use the existing final-50-tick score even on the longer schedules.
    lo = stop-50
    yaw = a['v'][lo:stop, 2]
    target = a['u'][start, 2]
    owner = a['owner'][start:stop]
    change = np.flatnonzero(a['change'][start:stop])
    require(len(change) == 1 and owner[-1] == (1 if target else 2), 'not a live handover')
    switch = start+int(change[0])
    before = max(0, switch-lo)
    info = dict(start=start, stop=stop, scored_from=lo, switch=switch, wait_ms=10*(switch-start))
    if not target:
        # Nonnegative contributions cannot be undone later by counter-rotation.
        spent = np.cumsum(np.abs(yaw))*.01
        exceed = np.flatnonzero(spent > .04)
        return dict(info, first_excess_end=lo+int(exceed[0])+1 if exceed.size else None,
                    mppi_rad=float(spent[before-1]) if before else 0.,
                    total_rad=float(spent[-1]), exhausted_by_mppi=bool(before and spent[before-1]>.04))
    # Exact additive decomposition of the signed tracking error. The middle
    # reference is an isolated replay from zero at admission, not logged yaw.
    ref = ramp(target, stop-switch)[max(0, lo-switch):]
    unit = 100./(50*target)
    wait = float((target-yaw[:before]).sum()*unit)
    limiter = float((target-ref).sum()*unit)
    residual = float((ref-yaw[before:]).sum()*unit)
    reached = float(yaw.sum()*unit)
    np.testing.assert_allclose(wait+limiter+residual+reached,100.,rtol=0,atol=1.e-9)
    return dict(info, pre_admission_loss_pp=wait, reference_ramp_pp=limiter,
                post_reference_gap_pp=residual, measured_pct=reached)


def run(previous, root):
    out = []
    for profile in ('original','two','four'):
        for key in ('WQ','SE'):
            for seed in (1214001,1214005):
                tag = f'{profile}-{key}-{seed}'
                paths = {role:previous/'results'/folder/f'transfer-{tag}-{role}.npz'
                         for folder,role in [('xfer_manual','mpc'),('solo_manual','D2'),('xfer_final','bearing')]}
                if profile == 'four' and seed == 1214001:
                    paths['gh17'] = root/'gh17/results'/f'study-Prime-{tag}-cold.npz'
                trials = {role:load(path) for role,path in paths.items()}
                a = trials['bearing']
                edges = a['case']['edges']
                for role,b in trials.items():
                    require(b['complete'] and b['case']['key']==key and b['case']['seed']==seed
                            and b['case']['edges']==edges, 'mismatched schedule')
                    np.testing.assert_array_equal(a['u'],b['u'])
                    if role=='gh17':
                        for field in ('rows','write','source'):
                            np.testing.assert_array_equal(a[field],b[field])
                events = [budget(a,s,t) for s,t in zip(edges,edges[1:]+[a['case']['n']],strict=True)]
                first = events[0]['switch']
                for field,end in [('rows',first+1),('write',first)]:
                    np.testing.assert_array_equal(a[field][:end],trials['mpc'][field][:end])
                out.append(dict(tag=tag, sha256={k:fingerprint(p) for k,p in paths.items()},
                                events=events, segments={k:list(segments(v)) for k,v in trials.items()}))
    return out


if __name__ == '__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('previous',type=Path)
    parser.add_argument('root',type=Path)
    args=parser.parse_args()
    report=run(args.previous,args.root)
    (args.root/'handover/yaw-budget.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
