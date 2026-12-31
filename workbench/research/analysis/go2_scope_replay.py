"""Replay only the 220-tick release using the frozen 20 ms admission recordings.

Differences after the first new motor write are conditional on the original
observations. No pose or outcome for a changed controller is generated here.
"""
from argparse import ArgumentParser
import csv
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from elesim_sim.robot.go2.home_gait import controller, equations

from ..experiments import go2_arm_settle as settle
from ..experiments import go2_observation_lead as lead
from ..experiments.go2_compound_finish import LoadedFinish
from ..experiments.go2_repair_finish import RepairFinish
from . import go2_lead_scope as prior
from .go2_arm_settle import delivered
from .go2_compound_audit import fingerprint
from .go2_lateral_support import FEET, physical
from .go2_precision_trials import save_table


VALIDATION = 'afcfb0c231879c3fb012573afbb5b21b1b5342e37f8f9682935a1a046f6c6052'
PLANS = '9bcf98a28179f49afab3b9150ae4953e3f71b78f99afc3a32c74b374ed2e8c4c'
MODES = ('shape', 'predict', 'both')
# Same largest acceptable motor reconstruction error as go2_arm_settle.replay.
TOLERANCE = 1.e-5


def observation(x):
    """Reconstruct encoder precision lost when concatenating sensor channels."""
    if x.shape != (52,) or not np.isfinite(x).all():
        raise ValueError('Expected the complete delivered sensor packet')
    single = x.astype(np.float32)
    for a, b in ((0, 3), (6, 13), (16, 40)):
        if not np.array_equal(single[a:b], x[a:b]):
            raise ValueError('Changed encoder precision')
    return controller.Sample(
        pos=single[None, :3], rot=Rotation.from_euler('xyz', x[None, 3:6]).inv(),
        world_velocity=single[None, 10:13], omega=x[None, 13:16],
        q=single[None, 16:28], dq=single[None, 28:40],
        feet=x[40:].reshape(1, 4, 3), loads=single[None, 6:10])


def braking(c, stand, ref, enabled, initial):
    if (c.get('observation_lead') != 'admit' or c.get('delay') != 2 or c['path'] != 'D2'
            or any(k in c for k in ('switch', 'arm_settle', 'correction', 'lateral_support'))):
        raise ValueError('Not the admission-only experiment')
    landing, repair = (lead.placement_classes(LoadedFinish, RepairFinish)
                       if enabled else (LoadedFinish, RepairFinish))
    direction = c['key'][0]
    if direction == 'W':
        finish = repair(ref, stand, c['event_stop'])
        finish.swing_speed = c['turn_swing_speed']
        finish.prepare_release(initial)
        return finish
    if direction == 'S' and c['reverse_turn']:
        return repair(ref, stand, c['reverse_stop'])
    if direction in 'AD' and c['lateral_limit'] <= .35:
        return landing(ref, stand)
    raise ValueError('Unrecognized route')


def check_write(recorded, torque, goal, phase, stage):
    """Compare the unchanged output against the recording before every probe."""
    if recorded.shape != (19,) or recorded[0] != 1 or recorded[1] != int(goal is not None):
        raise ValueError('Owner or write kind changed')
    if (phase if goal is not None else 'zero') != stage:
        raise ValueError('Landing timeline changed')
    expected = goal if goal is not None else torque[equations.LEG_ORDER]
    error = float(np.max(abs(expected-recorded[7:])))
    if not np.isfinite(error) or error > (TOLERANCE if goal is not None else 0.):
        raise ValueError('Reference motor write mismatch')
    return error


def timing(changed, violation):
    """A write at k can only affect the measured physical state at k+1."""
    first = next(iter(changed), None)
    comparable = first is not None and violation is not None
    return dict(first_change=first, earliest_effect=None if first is None else first+1,
                advance_ticks=violation-first if comparable else None,
                before_violation=first < violation if comparable else None)


def trial(path, record, ref):
    with np.load(path, allow_pickle=False) as z:
        c, rows = json.loads(str(z['case'])), z['rows']
        enabled = prior.decision(z, recorded=True)['enabled']
        x = delivered(z, c, rows)
        stages, trace, writes = z['stages'], z['trace'], z['write']
        stand, entry = z['stand'], int(z['entry'])
        physical_ref = ({k: z['capture_'+k] for k in ('joints', 'feet', 'rpy', 'body')}
                        if c['pose'] == 'capture' else ref)
    n = c['n']
    if len(rows) != n+221 or len(writes) != n+220 or trace.shape != (n+220, 39):
        raise ValueError('Incomplete 220-tick stop')
    # Physical truth is only used for labeling. The position controller
    # receives x[k], which already carries both sensor noise and delay.
    failures, measured = physical(rows[n:], physical_ref)
    finish = braking(c, stand, ref, enabled, observation(x[n]))
    laws = {mode: settle.ArmSettle(dict(mode=mode)) for mode in MODES}
    release = trace[n-1, :3]
    errors = []
    position = []
    probe = []
    for a in range(220):
        k = n+a
        s = observation(x[k])
        if getattr(finish, 'departing', None) is not None:
            finish.observe_release(a, s)
        factor = finish.ramp_factor(a) if isinstance(finish, RepairFinish) else max(0., 1.-a/24.)
        np.testing.assert_allclose(release*factor, trace[k, :3], rtol=0., atol=1.e-12)
        # The replay starts after the CTS request, with its recorded torque.
        # There is no actor inference or simulator advance.
        tau = trace[k, 15:27]
        if enabled and a >= 24:
            finish.projection = lead.propagate(s)
        goal = finish.command(s, tau) if a >= 24 else None
        error = check_write(writes[k], tau, goal, finish.phase, stages[k])
        errors.append(error)
        if goal is None:
            continue
        position.append(k)
        prior_rate = laws['both'].rate
        changes = {m: law.apply(finish, s, goal)-goal for m, law in laws.items()}
        if len(finish.done) != 4 or finish.leg is not None:
            if any(v.any() for v in changes.values()):
                raise ValueError('Correction precedes four-foot acceptance')
            continue
        if len(probe) >= 60:
            if any(v.any() for v in changes.values()):
                raise ValueError('Correction extends beyond its 60-tick budget')
            continue
        law = laws['both']
        span = settle.footprint(s.feet[0], ref['feet'], s.rot[0])
        moment = settle._predict(s.omega[0], prior_rate, law.rate)
        event = dict(name=c['name'], tick=k, after=a, sensed_tick=k-2, stage=stages[k],
                     actual_speed_mm_s=measured['speed_mm_s'][a],
                     actual_omega_rad_s=measured['omega_rad_s'][a],
                     actual_foot_mm=measured['max_xy_mm'][a], worst_foot=measured['worst_foot'][a],
                     failed=' '.join(key for key, val in failures.items() if val[a]),
                     sensed_speed_mm_s=1000.*float(np.linalg.norm(s.world_velocity)),
                     sensed_omega_rad_s=np.linalg.norm(s.omega), sensed_min_load_n=s.loads.min(),
                     shape_mm=1000.*np.linalg.norm(span, axis=1).max(), armed=law.armed,
                     bearing=law.bearing, damp_age=getattr(finish, 'landing_age', -1),
                     predictor_before_gates=moment, reference_error_rad=error)
        for m, delta in changes.items():
            event[m+'_rad'] = float(abs(delta).max())
        for j, toe in enumerate(FEET):
            event[toe+'_rad'] = float(abs(changes['both'].reshape(4, 3)[j]).max())
        if event['both_rad'] > .015+1.e-10 or not np.isfinite(changes['both']).all():
            raise ValueError('Unbounded correction')
        probe.append(event)
    if position != list(range(entry, n+220)) or len(probe) != 60:
        raise ValueError('Unexpected position owner or settling window')
    d = dict(name=c['name'], domain=c['domain'], key=c['key'], enabled=enabled, release=n,
             task_pass=record['task_pass'], final_ticks=record['final_ticks'],
             first_cause=record['first_cause'], first_violation=record['first_violation'],
             force_writes=entry-n, position_writes=len(position),
             max_reference_error_rad=max(errors), peak_error_tick=n+int(np.argmax(errors)),
             window_error_rad=max(e['reference_error_rad'] for e in probe),
             four_accepted_after=probe[0]['after'], hold_after=int(np.flatnonzero(stages[n:]=='hold')[0]),
             shape_first8_mm=max(e['shape_mm'] for e in probe[:8]), sha256=record['sha256'])
    for mode in MODES:
        active = [e for e in probe if e[mode+'_rad'] > 0.]
        d[mode+'_first_after'] = active[0]['after'] if active else None
        d[mode+'_ticks'] = len(active)
        d[mode+'_peak_rad'] = max(e[mode+'_rad'] for e in probe)
    changed = [e for e in probe if e['both_rad'] > 0.]
    d.update(timing([e['tick'] for e in changed], int(record['first_violation'] or 0) or None))
    d['first_delta_rad'] = changed[0]['both_rad'] if changed else 0.
    return d, probe if changed else []


def cases(out):
    prior.verify_inputs(out)
    checks = out/'checks'
    table = checks/'validation.csv'
    plan_index = checks/'validation-plans.json'
    if fingerprint(table) != VALIDATION or fingerprint(plan_index) != PLANS:
        raise ValueError('Different scope cohort')
    # Only maintained source modules are imported. Pin the braking and
    # observation implementations to those used to generate the recordings.
    for name in ('go2_arm_settle', 'go2_lateral_damping', 'go2_repair_finish',
                 'go2_compound_finish', 'go2_observation_lead'):
        code = Path(settle.__file__).with_name(name+'.py')
        if fingerprint(code) != fingerprint(out/'src'/code.name):
            raise ValueError('Different replay source '+name)
    for module in (controller, equations):
        code = Path(module.__file__)
        if fingerprint(code) != fingerprint(out/'src/home_gait'/code.name):
            raise ValueError('Different measurement or leg ordering')
    with table.open(newline='') as stream:
        records = [r for r in csv.DictReader(stream) if r['policy'] == 'admit']
    archive = {r['name']: r for r in records}
    if len(records) != 32 or len(archive) != 32:
        raise ValueError('Incomplete admission records')
    stand = prior.stand_reference(out)
    for lane, digest in json.loads(plan_index.read_text())['plans'].items():
        plan = out/'plans'/(lane+'.json')
        if fingerprint(plan) != digest:
            raise ValueError('Changed scope validation plan')
        for c in json.loads(plan.read_text()):
            if c.get('observation_lead') != 'admit':
                continue
            record = archive.pop(c['name'])
            file = out/'results'/(c['name']+'.npz')
            checked = prior.scored(file, c, lane, digest, stand)
            for field in ('task_pass', 'enabled', 'final_ticks', 'first_violation', 'first_cause',
                          'safe', 'verified', 'sha256'):
                value = checked[field]
                if record[field] != ('' if value is None else str(value)):
                    raise ValueError('Inconsistent registered score '+field)
            yield file, record
    if archive:
        raise ValueError('Unmatched admission trials')


def replay(root):
    out = root/'scope'
    with np.load(out/'src/home_gait/loaded_stand.npz', allow_pickle=False) as z:
        ref = dict(z)
    summary, ticks = [], []
    for file, record in cases(out):
        item, activated = trial(file, record, ref)
        summary.append(item)
        ticks.extend(activated)
    return summary, ticks


def run(root):
    records, ticks = replay(root)
    for name, rows in (('replay.csv', records), ('replay-ticks.csv', ticks)):
        save_table(root/'scope/checks'/name, rows)
    print('Replayed', len(records), 'changed', sum(bool(d['both_ticks']) for d in records),
          'max reference error', max(d['max_reference_error_rad'] for d in records))


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    run(**vars(parser.parse_args()))
