"""Prepare and execute one certified continuous Home trajectory on a capable Sim."""
import time
import uuid
from threading import Event

import numpy as np

from elesim_protocol.timed_arm import MAX_SAMPLES
from elesim_pilot.arm_trajectory import StaleArmMeasurement
from .approach import stationary_arm_fractions
from .manual_collision import ArmClearanceViolation
from .return_path import home_waypoints, home_world_boxes, require_home_shortcut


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


class HomeBodyMoving(RuntimeError):
    """Fresh base measurements exist, but the stationary motion gate is open."""


def run_home(planner, guard, feedback, goal, profile, send, status, *, observed=None, previous=None, pool=None, return_via=None, proofs=None):
    """Yield between certificates and while awaiting source-matched Sim feedback."""
    remaining = None
    deadline = time.monotonic() + 120.
    interrupted = 0
    edge_proofs = {} if proofs is None else proofs
    while True:
        remaining = yield from _home_attempt(
            planner, guard, feedback, goal, profile, send, status, observed,
            previous, pool, return_via, remaining, deadline, interrupted, edge_proofs)
        if remaining is None:
            return
        remaining, outcome = remaining
        if outcome == 'completed_chunk':
            previous = None
            continue
        if outcome == 'interrupted':
            previous = None
            interrupted += 1
        if remaining:
            # Count physical time covered by new body measurements, not Pilot polls.
            anchor = None
            while time.monotonic() < deadline:
                try:
                    host, _, frame, _ = feedback()
                except (HomeBodyMoving, StaleArmMeasurement):
                    anchor = None
                    yield
                    continue
                stamp = host.go2_base_sim_time_s
                if stamp is None:
                    anchor = None
                    yield
                    continue
                if anchor is None or moved(anchor, frame) or stamp < last_stamp:
                    anchor, first = frame.copy(), stamp
                last_stamp = stamp
                if stamp - first >= .20:
                    break
                yield
            else:
                raise RuntimeError('timed Home timeout waiting for stable body')


def prepare_home_proofs(planner, guard, measured, goal, profile, observed):
    proofs = {}
    attempt = _home_attempt(planner, guard, lambda: measured, goal, profile, None, None,
                            observed, None, None, None, None, time.monotonic()+120., 0,
                            proofs, proof_only=True)
    try:
        next(attempt, None)
    except ValueError:
        return {}
    return proofs


def moved(reference, current):
    return (np.linalg.norm(reference[:3, 3] - current[:3, 3]) > .002
            or np.linalg.norm(reference[:3, :3] - current[:3, :3]) > .003)


def center_reach(geometry):
    """Bound world displacement per unit rotation of the arm frame."""
    arm = geometry.arm
    lengths = {arm.base: 0.}
    for joint in arm.joints:
        length = lengths[joint['parent']] + np.linalg.norm(joint['t'][:3, 3])
        if joint['kind'] == 'prismatic':
            stroke = joint['multiplier'] * arm.bounds[joint['index']] + joint['offset']
            length += np.linalg.norm(joint['axis']) * np.max(abs(stroke))
        lengths[joint['child']] = length
    return max(lengths[name] + np.max(np.linalg.norm(arm.local[name], axis=1))
               for name in arm.names) + np.max(geometry._tracking_margin)


def _home_attempt(planner, guard, feedback, goal, profile, send, status, observed,
                  previous, pool, return_via, remaining, deadline, interrupted, edge_proofs, *, proof_only=False):
    try:
        host, start, frame, body = feedback()
    except (HomeBodyMoving, StaleArmMeasurement):
        return remaining or [goal], 'stale_start'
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
    drift_reach = max(center_reach(geometry), center_reach(observed)) if observed is not None else reach
    cancel_check = Event()
    def check(a, b):
        if cancel_check.is_set():
            raise InterruptedError('Home certification cancelled')
        if time.monotonic() >= deadline:
            raise RuntimeError('timed Home timeout during certification')
        require_home_shortcut(guard, a, b, floor, body, None, boxes)
        if observed is not None:
            result = observed.certify_segment(a, b)
            if not result['accepted']:
                raise ValueError('observed surface on Home path: ' + result['reason'])

    # Each edge proves the ordinary tracking tube plus this extra world-space
    # clearance, or falls back to the ordinary tube if the scene is tight.
    # The smallest spare clearance bounds a new reference for the whole path.
    spare_clearance = 0.

    def check_world_only(a, b):
        # The cached path already covers arm, housing and arm-frame cuboids.
        # Bound each sphere over this subinterval for the two world-frame tests.
        if cancel_check.is_set():
            raise InterruptedError('Home certification cancelled')
        if time.monotonic() >= deadline:
            raise RuntimeError('timed Home timeout during certification')
        mid = (a+b)/2
        half = abs(b-a)/2
        centers = geometry._centers(mid)
        below = (centers @ floor[2, :3] + floor[2, 3] - geometry._radii
                 - geometry.margin_m - geometry._tracking_margin - geometry._lipschitz @ half)
        if np.any(below <= 0) or (observed.tree is not None and
                np.any(observed._gaps(mid) - observed._lipschitz @ half <= 0)):
            raise ValueError('Home world obstacle bound')

    def certify_edge(a, b):
        nonlocal spare_clearance
        axes = np.flatnonzero(a != b)
        if observed is None:
            return certify_straight(check, a, b, geometry.arm.uncertainty)
        if len(axes) == 1:
            axis = axes[0]
            key = (id(observed.tree), axis, tuple(np.delete(a, axis)))
            lo, hi = sorted((a[axis], b[axis]))
        else:
            # While retracting, the subsequent angular edge is identical across
            # restarts. Only exact endpoints may reuse a multi-axis proof.
            key = (id(observed.tree), tuple(a), tuple(b))
            lo = hi = 0.
        # An intrinsic proof also depends on the rigid mount and cuboids.
        key = (None if body is None else body.tobytes(),
               tuple((p.tobytes(), r.tobytes(), h.tobytes()) for p, r, h in boxes), key)
        cached = edge_proofs.get(key)
        world_only = False
        if cached:
            old_frame, old_lo, old_hi, slack = cached
            shift = np.linalg.norm(old_frame[:3, 3]-frame[:3, 3])
            turn = np.linalg.norm(old_frame[:3, :3]-frame[:3, :3])
            world_only = old_lo <= lo <= hi <= old_hi
            if world_only and shift + drift_reach*turn <= slack:
                spare_clearance = min(spare_clearance, slack - shift - drift_reach*turn)
                return
        slack = .010
        floor[2, 3] -= slack
        observed.margin_m += slack
        try:
            certify_straight(check_world_only if world_only else check, a, b, geometry.arm.uncertainty)
        except ValueError:
            pass
        else:
            edge_proofs[key] = (frame.copy(), lo, hi, slack)
            return
        finally:
            floor[2, 3] += slack
            observed.margin_m -= slack
        spare_clearance = 0.
        certify_straight(check, a, b, geometry.arm.uncertainty)
        edge_proofs[key] = (frame.copy(), lo, hi, 0.)

    def prepare(points, *, straight=False):
        # Certify the proposed geometric route before issuing any part of it.
        # Prefixes sent to fit the wire budget lie on these very same segments.
        nonlocal spare_clearance
        spare_clearance = .010 if observed is not None else 0.
        smooth = (straight or interrupted >= 2) and observed is not None
        # Ideal Sim prescribes the certified positions. Keep the launch and
        # braking ramps but reserve the slower cruise for compliant tracking.
        ideal = profile.get('arm_control_mode') == 'ideal' and profile.get('mirroring') is False
        scale = 4. if smooth and interrupted < 2 and not ideal else 1.
        ramp = .5 if interrupted < 2 else .12
        for a, b in zip(points, points[1:]):
            if straight or interrupted >= 2:
                certify_edge(a, b)
            else:
                spare_clearance = 0.
                check(a, b)
        samples = [start.tolist()]
        sent_points = [start]
        end_ticks = []
        max_ticks = min(MAX_SAMPLES-1, int(24./dt))
        for edge, (a, b) in enumerate(zip(points, points[1:])):
            count = max(1, int(np.ceil(np.max(abs(b-a)/(rates*dt)))))
            available = max_ticks - (len(samples)-1)
            # Each split has its own stop ramp. Leave room for roundoff in
            # ceil(end / dt) when the wire budget is an exact multiple of dt.
            cruise_ticks = (available - (int(np.ceil(ramp/dt)) + 1 if smooth else 0)) // int(scale)
            if cruise_ticks < 1:
                return samples, end_ticks, sent_points, points[edge+1:], False
            partial = count > cruise_ticks
            if partial:
                parts = int(np.ceil(count / cruise_ticks))
                b = a + (b-a)/parts
                count = int(np.ceil(count/parts))
            if smooth:
                fractions = stationary_arm_fractions(count, dt, duration_scale=scale, max_ramp_s=ramp)
                segment = a + fractions[1:, None]*(b-a)
            else:
                segment = np.linspace(a, b, count+1)[1:]
            segment[-1] = b
            samples.extend(segment.tolist())
            sent_points.append(b)
            end_ticks.append(len(samples)-1)
            if partial:
                return samples, end_ticks, sent_points, points[edge+1:], True
        return samples, end_ticks, sent_points, [], False

    if proof_only:
        # Speculation cannot send commands or call a motion planner. Keep only
        # proofs accepted by the normal endpoint, frame and world checks.
        certify_edge(start, goal)
        return

    def certified(points, *, straight=False):
        if pool is None:
            yield
            return prepare(points, straight=straight)
        future = pool.submit(prepare, points, straight=straight)
        try:
            while not future.done():
                if time.monotonic() >= deadline:
                    raise RuntimeError('timed Home timeout during certification')
                yield
            return future.result()
        finally:
            if not future.done():
                cancel_check.set()
                future.cancel()

    points = [start, goal] if remaining is None else [start, *remaining]
    split_for_recovery = False
    if interrupted >= 2 and observed is not None and len(points) == 2 and np.array_equal(points[-1], goal):
        # Repeated stops on a coupled sweep: retract the slide first to unload
        # the roll axis. Certify both edges before dispatching the new route.
        if goal[0] < start[0] - guard.geometry.arm.uncertainty[0]:
            retract = start.copy()
            retract[0] = goal[0]
            if np.any(abs(retract[1:]-goal[1:]) > guard.geometry.arm.uncertainty[1:]):
                points = [start, retract, goal]
                split_for_recovery = True
    try:
        samples, ends, points, pending_goals, partial_edge = yield from certified(points, straight=len(points)==2)
    except ValueError:
        samples = None
        if split_for_recovery:
            # A rejected axis-separated path does not disqualify the original
            # coupled motion. Test it from the new measured frame.
            try:
                samples, ends, points, pending_goals, partial_edge = yield from certified([start, goal], straight=True)
            except ValueError:
                pass
        if samples is None and remaining is None and return_via is not None:
            points = [start, np.asarray(return_via, dtype=float), goal]
            try:
                samples, ends, points, pending_goals, partial_edge = yield from certified(points)
            except ValueError:
                pass
        if samples is None:
            route = yield from planner.resident_home_path(start, goal)
            points = [start, *home_waypoints(start, route[1:-1], goal)]
            samples, ends, points, pending_goals, partial_edge = yield from certified(points)
    def remaining_after(tick):
        # A wire split lies on an existing edge and need not survive a stop.
        real_ends = zip(points[1:-1], ends[:-1]) if partial_edge else zip(points[1:], ends)
        return [p for p, end in real_ends if end > tick] + pending_goals

    ident=uuid.uuid4().hex
    def verify_pose():
        host, measured, current_frame, _=feedback()
        if not host.reply_ok:raise RuntimeError(host.reply_reason or 'Home command rejected')
        return measured,current_frame
    try:
        measured,current_frame=verify_pose()
    except (HomeBodyMoving, StaleArmMeasurement):
        return remaining_after(-1), 'stale_start'
    # A meaningful change of base pose invalidates the planning snapshot.
    if moved(frame, current_frame):
        if time.monotonic() < deadline:
            # Still stopped. The worker's result belongs to the old frame.
            return remaining_after(-1), 'stale_start'
        raise RuntimeError('Home base moved during certification')
    if np.any(abs(measured-start)>guard.geometry.arm.uncertainty):
        raise RuntimeError('Home start moved during certification')
    from elesim_protocol.timed_arm import validate
    command=validate(dict(id=ident,operation='start_home',dt_s=dt,q=samples))
    sent=time.monotonic();last=sent;finished=False
    print(f"[pilot] timed Home start {ident} samples={len(samples)} edges={len(points)-1}",flush=True)
    if sent >= deadline:
        raise RuntimeError('timed Home timeout')
    def covered_reference(current):
        # Charge total drift to the original proof, including when assigning
        # the first execution reference after path preparation.
        shift = np.linalg.norm(frame[:3, 3] - current[:3, 3])
        turn = np.linalg.norm(frame[:3, :3] - current[:3, :3])
        return shift + drift_reach*turn <= spare_clearance

    reference = current_frame.copy() if covered_reference(current_frame) else frame
    send(command)
    try:
        while True:
            yield
            try:
                measured,current_frame=verify_pose()
                frame_invalid = moved(reference, current_frame)
                if not frame_invalid and spare_clearance > 0.:
                    # Re-anchor only after an ordinary in-tolerance feedback
                    # step. Always charge total drift to the immutable proof.
                    if covered_reference(current_frame):
                        reference = current_frame.copy()
            except (HomeBodyMoving, StaleArmMeasurement) as exc:
                frame_invalid = True
                stop_reason = f'{type(exc).__name__}: {exc}'
            else:
                if frame_invalid:
                    translation = np.linalg.norm(reference[:3, 3]-current_frame[:3, 3])
                    rotation = np.linalg.norm(reference[:3, :3]-current_frame[:3, :3])
                    stop_reason = f'body frame drift {translation*1000:.3f} mm, rotation norm {rotation:.6f}'
            if frame_invalid:
                # The Sim owns trajectory progress. Freeze the old id and use its
                # final acknowledged tick before discarding completed segments.
                send(dict(id=ident, operation='cancel'))
                finished = True
                stop_deadline = time.monotonic()+1.
                print(f'[pilot] Home cancel {ident}: {stop_reason}', flush=True)
                while time.monotonic() < stop_deadline:
                    yield
                    stopped = status()
                    if stopped.get('id') != ident:
                        continue
                    if stopped.get('state') == 'cancelled' and stopped.get('reason') != 'operator_cancelled':
                        raise RuntimeError('timed Home: '+str(stopped.get('reason')))
                    if stopped.get('state') in {'cancelled', 'completed'}:
                        tick = stopped['tick']
                        if not 0 <= tick < len(samples):
                            raise RuntimeError('invalid stopped Home tick')
                        suffix = remaining_after(tick)
                        print(f'[pilot] Home stopped at tick {tick}, remaining joint displacement={(goal-samples[tick]).tolist()}, recertifying {len(suffix)} remaining edges', flush=True)
                        if time.monotonic() >= deadline:
                            raise RuntimeError('timed Home timeout after confirmed stop')
                        return suffix or [goal], 'interrupted'
                raise RuntimeError('timed Home stop was not acknowledged')
            report=status();now=time.monotonic()
            if now>deadline:raise RuntimeError('timed Home timeout')
            if report.get('id')!=ident:
                if now-sent>1:raise RuntimeError('timed Home was not acknowledged')
                continue
            if report['state']=='cancelled':raise RuntimeError('timed Home: '+report.get('reason','cancelled'))
            if report['state']=='completed':
                if report['tick']!=len(samples)-1:raise RuntimeError('incomplete timed Home')
                if np.all(abs(measured-points[-1])<=guard.geometry.arm.uncertainty):
                    print(f"[pilot] timed Home measured complete {ident}",flush=True)
                    finished=True
                    if pending_goals:
                        return pending_goals, 'completed_chunk'
                    return
            elif now-last>.1:
                send(dict(id=ident,operation='keepalive'));last=now
    finally:
        if not finished:send(dict(id=ident,operation='cancel'))
