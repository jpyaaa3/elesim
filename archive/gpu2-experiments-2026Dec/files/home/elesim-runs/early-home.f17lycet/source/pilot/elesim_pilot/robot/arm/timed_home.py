"""Prepare and execute one certified continuous Home trajectory on a capable Sim."""
import time
import uuid

import numpy as np

from .manual_collision import ArmClearanceViolation
from .return_path import home_world_boxes, require_home_shortcut


def certify_straight(check, start, goal, uncertainty=None):
    """Keep successful joint-box proofs; bisect only inconclusive intervals."""
    delta = goal - start
    length_sq = float(delta @ delta)
    pending = [(0., 1., 0)]
    checks = 0
    while pending:
        lo, hi, depth = pending.pop()
        checks += 1
        try:
            check(start + lo*delta if lo else start, start + hi*delta if hi < 1 else goal)
        except ValueError as exc:
            on_path = False
            if isinstance(exc, ArmClearanceViolation):
                t = np.clip((exc.q-start) @ delta / length_sq, lo, hi) if length_sq else lo
                on_path = np.allclose(exc.q, start + t*delta, atol=1e-10, rtol=0.)
            reason = str(exc)
            uncertain = isinstance(exc, ArmClearanceViolation) or any(part in reason for part in (
                'within budget', 'certificate_budget', 'obstacle bound'))
            split = uncertain and not on_path and depth < 5 and checks + len(pending) + 2 <= 64 and length_sq > 0.
            parts = 2
            if split and depth == 0 and uncertainty is not None:
                # A long four-axis box contains many configurations far from
                # the commanded line. Start its retry at tracking-tube scale.
                parts = int(np.clip(np.ceil(np.max(abs(delta)/(8*uncertainty))), 2, 32))
            decision = ('bisected' if parts == 2 else f'split into {parts}') if split else 'rejected'
            witness = ''
            if isinstance(exc, ArmClearanceViolation):
                location = 'on path' if on_path else 'off path'
                witness = f' ({location}, q={exc.q.tolist()})'
            print(f'[pilot] Home straight interval [{lo:.5f}, {hi:.5f}] {decision}: {reason}{witness}', flush=True)
            if not split:
                raise
            edges = np.linspace(lo, hi, parts+1)
            pending.extend((edges[i], edges[i+1], depth+1) for i in reversed(range(parts)))


def run_home(planner, guard, feedback, goal, profile, send, status, *, observed=None, previous=None, pool=None, return_via=None):
    """Yield between certificates and while awaiting source-matched Sim feedback."""
    import hashlib
    from scipy.spatial import cKDTree
    from types import SimpleNamespace
    import logging
    logging.getLogger(__name__).setLevel(logging.INFO)
    began = time.monotonic()
    host, measured_start, frame, body = feedback()
    inp = np.load('/trial/source/home-ab-input.npz')
    start = inp['start']
    if np.any(abs(measured_start-start) > guard.geometry.arm.uncertainty):
        raise RuntimeError(f'capture spawn mismatch {measured_start-start}')
    observed = SimpleNamespace(arm=guard.geometry.arm, margin_m=.015,
        tree=cKDTree(inp['local_cloud']@frame[:3,:3].T+frame[:3,3]))
    print('[ab] measured start',measured_start.tolist(),flush=True)
    if previous is not None and np.any(abs(start-previous)>guard.geometry.arm.uncertainty):
        # An outstanding goal must not move the start outside the checked tube.
        raise RuntimeError('timed Home needs a settled starting command')
    boxes = home_world_boxes(planner.world_path)
    if boxes is None:
        raise RuntimeError('timed Home requires a supported world for sweep checks')
    dt = float(profile['dt_s'])
    rates = np.asarray(profile['command_slew_per_s'],float)
    if rates.shape != (4,) or not np.isfinite(rates).all() or not np.all(rates>0) or not .005<=dt<=.05:
        raise RuntimeError('invalid Home actuator profile')
    # Bound every sphere center under the allowed translation and rotation
    # of the arm frame. Reserve that displacement in floor and cloud checks.
    geometry=guard.geometry
    middle=np.mean(guard.bounds,axis=1)
    reach=np.max(np.linalg.norm(geometry._centers(middle),axis=1)
                 + geometry._lipschitz @ (np.ptp(guard.bounds,axis=1)/2)
                 + geometry._tracking_margin)
    reserve=.002+.003*reach
    floor=frame.copy()
    floor[2,3]-=reserve
    if observed is not None:
        # ScanCollision owns mutable geometry state. Build an isolated checker
        # sharing the immutable observed tree for this return.
        from elesim_pilot.reconstruction.scan_collision import ScanCollision
        observed_copy=ScanCollision(observed.arm,frame.copy(),
                                    margin_m=observed.margin_m+reserve,reserve_tracking=True)
        observed_copy.tree=observed.tree
        observed=observed_copy
    def check(a, b):
        require_home_shortcut(guard, a, b, floor, body, None, boxes)
        if observed is not None:
            result = observed.certify_segment(a, b)
            if not result['accepted']:
                raise ValueError('observed surface on Home path: ' + result['reason'])

    def prepare(points, *, straight=False):
        samples = [start.tolist()]
        for a, b in zip(points, points[1:]):
            if straight:
                certify_straight(check, a, b, guard.geometry.arm.uncertainty)
            else:
                check(a, b)
            count = max(1, int(np.ceil(np.max(abs(b-a)/(rates*dt)))))
            samples.extend(np.linspace(a, b, count+1)[1:].tolist())
        return samples

    def certified(points, *, straight=False):
        if pool is None:
            yield
            return prepare(points, straight=straight)
        future = pool.submit(prepare, points, straight=straight)
        try:
            while not future.done():
                yield
            return future.result()
        finally:
            future.cancel()

    points = [start, goal]
    try:
        samples = yield from certified(points, straight=True)
    except ValueError:
        samples = None
        if return_via is not None:
            points = [start, np.asarray(return_via, dtype=float), goal]
            try:
                samples = yield from certified(points)
            except ValueError:
                pass
        if samples is None:
            points = list((yield from planner.resident_home_path(start, goal)))
            points[0], points[-1] = start, goal
            samples = yield from certified(points)
    # Replay exactly one common sampling of the certified straight geometry.
    # Any detour disqualifies the pair rather than replacing a certified path.
    delta = goal-start
    original = np.asarray(samples)
    fraction = (original-start)@delta/(delta@delta)
    if not np.allclose(original,start+fraction[:,None]*delta,rtol=0.,atol=1e-10) or np.any(np.diff(fraction)<0):
        raise RuntimeError('nonmatching A/B path')
    samples = np.linspace(start,goal,int(np.ceil(np.max(abs(delta)/(rates*dt))))+1).tolist()
    print('[ab] prepare_s',time.monotonic()-began,'samples',len(samples),'sha',hashlib.sha256(np.asarray(samples,dtype='<f8').tobytes()).hexdigest(),flush=True)
    ident=uuid.uuid4().hex
    def verify_pose():
        host, measured, current_frame, _=feedback()
        if not host.reply_ok:raise RuntimeError(host.reply_reason or 'Home command rejected')
        return measured,current_frame
    measured,current_frame=verify_pose()
    # A meaningful change of base pose invalidates the planning snapshot.
    if np.linalg.norm(frame[:3,3]-current_frame[:3,3])>.002 or np.linalg.norm(frame[:3,:3]-current_frame[:3,:3])>.003:
        raise RuntimeError('Home base moved during certification')
    if np.any(abs(measured-start)>guard.geometry.arm.uncertainty):
        raise RuntimeError('Home start moved during certification')
    from elesim_protocol.timed_arm import validate
    command=validate(dict(id=ident,operation='start_home',dt_s=dt,q=samples))
    sent=time.monotonic();last=sent;finished=False
    print(f"[pilot] timed Home start {ident} samples={len(samples)} edges={len(points)-1}",flush=True)
    send(command)
    try:
        while True:
            yield
            measured,current_frame=verify_pose()
            if np.linalg.norm(frame[:3,3]-current_frame[:3,3])>.002 or np.linalg.norm(frame[:3,:3]-current_frame[:3,:3])>.003:
                raise RuntimeError('Home base moved during execution')
            report=status();now=time.monotonic()
            if now-sent>120:raise RuntimeError('timed Home timeout')
            if report.get('id')!=ident:
                if now-sent>1:raise RuntimeError('timed Home was not acknowledged')
                continue
            if report['state']=='cancelled':raise RuntimeError('timed Home: '+report.get('reason','cancelled'))
            if report['state']=='completed':
                if report['tick']!=len(samples)-1:raise RuntimeError('incomplete timed Home')
                if np.all(abs(measured-goal)<=guard.geometry.arm.uncertainty):
                    print(f"[pilot] timed Home measured complete {ident}",flush=True)
                    finished=True
                    return
            elif now-last>.1:
                send(dict(id=ident,operation='keepalive'));last=now
    finally:
        if not finished:send(dict(id=ident,operation='cancel'))
