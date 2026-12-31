"""Independent reconstruction of E2 and E4 material and sensor observations."""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from copy import deepcopy
from pathlib import Path

import numpy as np

from ..experiments import go2_compound_domains as legacy
from ..experiments import go2_robust_domain as domain
from ..experiments import go2_robust_reserve_cases as inventory


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def development(prior):
    """Unsealed engineering samples. No evaluation draw, role or seed is used."""
    trials = json.loads((Path(prior)/'sealed/plan.json').read_text())
    by_key = {c['key']: c for c in trials if c.get('path') == 'D2'
              and c.get('condition', '').startswith('N-random-X2-')}
    batches = {'nominal': [], 'com': [], 'loaded': []}
    for f, key, delay, pulse in [
        (1, 'WQ', 10, 'travel'), (2, 'SE', 'dynamic', 'transfer'),
        (3, 'WE', 20, None), (4, 'DQ', 20, 'travel'),
        (5, 'AE', 'dynamic', 'transfer'), (6, 'WQ', 10, None),
        (7, 'DE', 'dynamic', None), (8, 'SQ', 20, 'brake')]:
        rng = random.Random(12161900 + f)
        c = deepcopy(by_key[key])
        for field in ('domain', 'push', 'arm_certificate'):
            c.pop(field, None)
        c.update(suite='E2', group=str(f), family=f, split='development', robust={'mode':'zero'},
                 film=False, n=350+5*f, tail=220, cmd=inventory.velocity(key), switch=[],
                 pose='home', dynamic=False, events=[], seed=12161900+f, noise_seed=12162000+f,
                 physical=dict(upper_mass_kg=4.5, com_mm=[0.,0.], terrain=dict(kind='flat')))
        settings = dict(delay=delay, mu=.954333+f*.011101, gain=.962+f*.007,
                        gyro_sigma=.008, upper_mass_kg=4.725, offset_axis='-y', offset_mm=7.68,
                        push_mode=pulse, push_axis=('+x','-x','+y','-y')[f%4], impulse_ns=.68)
        inventory._two(c, rng, settings)
        c['release_arm_servo'] = c['dynamic']
        p = c['physical']
        p.setdefault('foot_friction', [round(.8*c['mu'], 12)]*4)
        p.setdefault('leg_gain', [c['gain']]*4)
        inventory._sensors(c, rng, f==7)
        if c['dynamic'] or c['pose'] == 'capture':
            c['arm_certificate'] = deepcopy(by_key[key]['arm_certificate'])
        if c['dynamic']:
            c['events'].append(dict(type='arm',tick=0,end=c['n'],path='home_capture_home'))
        c['windows'] = inventory._scoring(c)
        batch = 'loaded' if f in (3,5,8) else 'com' if f==4 else 'nominal'
        for mode in (['control', 'active'] if pulse or f==6 else ['active']):
            item = deepcopy(c)
            name = f'domain-{f}-{key}-{mode}'
            item.update(name=name, id=name, condition=name)
            if mode == 'control':
                item['events'] = [e for e in c['events'] if e['type']=='arm']
            item.update(inventory._hashes(item))
            batches[batch].append(item)
    return batches


def write_development(root, prior):
    root = Path(root)/'domain/plans'
    root.mkdir(parents=True, exist_ok=True)
    for batch, cases in development(prior).items():
        _require(len({domain.model_key(c) for c in cases}) == 1, 'mixed batch')
        path = root/(batch+'.json')
        content = json.dumps(cases, indent=2, sort_keys=True)+'\n'
        if path.exists():
            _require(content==path.read_text(), 'refusing to replace '+str(path))
        else:
            path.write_text(content)
        print(path, len(cases), domain.model_key(cases[0]), hashlib.sha256(path.read_bytes()).hexdigest())


ORIGIN = Path(__file__).resolve().parents[3]/'payload/data/models/assemblies/zed-mini'
ORDER = np.arange(12).reshape(3, 4).T.ravel()


def _agree(a, b, what, atol=0., rtol=0.):
    a, b = np.asarray(a), np.asarray(b)
    _require(a.shape == b.shape and np.isfinite(a).all() and np.isfinite(b).all()
             and np.allclose(a, b, atol=atol, rtol=rtol), what)


def _mass(z, case):
    """Check the modified tensor and centroid against the *original* plate."""
    import io
    import xml.etree.ElementTree as ET

    def hashed(xml):
        buf = io.BytesIO()
        xml.write(buf)
        return hashlib.sha256(buf.getvalue()).hexdigest()

    key = domain.model_key(case)
    robot, arm, model = domain.variant(ORIGIN, key)
    model['key'] = list(key)
    model['arm_hash'] = model['source_arm_hash'] if key == (4.5,0.,0.) else hashed(arm)
    model['robot_hash'] = model['source_hash'] if key == (4.5,0.,0.) else hashed(robot)
    _require(json.loads(str(z['e2_model'])) == model, 'effective assembly fingerprint')
    live = json.loads(str(z['domain_live_links']))
    legacy._verify_mass(model, robot, live)
    _agree(z['domain_mass'], sum(live.values()), 'live system mass', 2.e-5)
    original = ET.parse(ORIGIN/'arm.physics.urdf')
    names = sorted(legacy._masses(original))
    _require(z['e2_names'].tolist() == names, 'inertia link order')
    kg = sum(live[name] for name in names)
    _agree(kg, key[0], 'live upper mass', 2.e-5)
    centers, tensors = [], []
    for name in names:
        link = original.find(f"./link[@name='{name}']")
        centers.append(np.fromstring(link.find('inertial/origin').get('xyz'),sep=' '))
        tensors.append(legacy._tensor(link))
    centers = np.array(centers)
    tensors = np.array(tensors)*(kg/sum(legacy._masses(original).values()))
    measured = z['e2_centers']
    i = names.index('plate')
    shift = measured[i]-centers[i]
    delta = shift*live['plate']/kg*1000.
    _agree(delta, [*key[1:], 0.], 'effective upper COM', 1.e-4)
    centers[i] += shift
    _agree(measured, centers, 'changed non-plate origin', 2.e-7)
    tensors[i] -= live['plate']*(np.dot(shift,shift)*np.eye(3)-np.outer(shift,shift))
    eig = np.linalg.eigvalsh(tensors)
    _require((eig > 0).all() and (eig[:,0]+eig[:,1] >= eig[:,2]-1.e-10).all(), 'invalid inertia')
    _agree(z['e2_tensors'], tensors, 'modified link tensor', 2.e-9, 2.e-5)
    _agree(z['e2_principal'], eig, 'live principal inertia', 2.e-9, 2.e-5)
    return dict(mass_kg=float(z['domain_mass']), upper_kg=kg, com_mm=delta[:2].tolist(),
                inertia_links=len(names), body_model=model['robot_hash'])


def _sensors(z, case, rows):
    """Reconstruct delivered samples using independent piecewise clocks."""
    ticks = np.arange(len(rows))
    clocks = []
    schedules = case['physical']['delay_ticks']
    for stream in ('joints','loads','arm','imu'):
        steps = np.asarray(schedules[stream])
        _require(steps.dtype.kind in 'iu' and steps.ndim==2 and steps.shape[1]==2
                 and len(steps) and steps[0,0]==0 and (np.diff(steps[:,0])>0).all()
                 and (steps[:,0]<=case['n']+220).all()
                 and np.isin(steps[:,1], {'E1':[0,1], 'E2':[1,2], 'E4':[0]}[case['suite']]).all(),
                 'invalid sensor schedule')
        offset = steps[np.searchsorted(steps[:,0], ticks, side='right')-1, 1]
        clocks.append(np.maximum(0, ticks-offset))
    expected = np.array(clocks).T
    _require(z['sensor_timestamp'].dtype.kind in 'iu' and int(z['domain_ticks'])==len(rows),
             'sensor record length')
    _agree(z['sensor_timestamp'], expected, 'capture timestamp')
    joint, load, arm, imu = clocks
    _require(np.array_equal(joint,arm), 'actor timestamp does not represent arm sample')
    noise = np.random.default_rng(case['noise_seed']).normal(0.,case['gyro_sigma'],(len(ticks),3))
    _agree(z['domain_gyro_noise'],noise,'gyro sequence')
    # Reconstruct from unperturbed observations used by the safety and scoring paths.
    data = np.c_[rows[imu,1:4],np.deg2rad(rows[imu,4:7]),rows[load,10:14],
                 rows[imu,14:17],rows[imu,17:20]+noise,rows[joint,20:56]]
    _agree(z['domain_sensed'],data,'leg observation',1.e-7)
    q = z['e2_arm_truth']
    _require(q.shape==(len(rows),24) and np.isfinite(q).all(), 'arm observations')
    _agree(z['e2_arm_sensed'],q[arm],'delivered arm sample')
    if 'rl_sensors' in z:
        _agree(z['rl_sensors'], np.c_[ticks,joint,q[arm]][:-1], 'actual actor observation')
    if 'robust_feedback' in z:
        _agree(z['robust_feedback'], np.c_[rows[:,56:59],data[:,3:6],data[:,10:16],
                                          data[:,6:10],data[:,16:]][:-1],
               'delivered policy observation',1.e-7)
    elapsed = np.diff(expected,axis=0)
    return dict(age_ticks=(ticks[:,None]-expected).max(0).tolist(),
                sensor_repeats=(elapsed==0).sum(0).tolist(),sensor_skips=(elapsed>1).sum(0).tolist(),
                relative_imu_ticks=int(np.count_nonzero(imu!=joint)),
                gyro_noise_rms=float(np.sqrt(np.mean(noise**2))))


def _actuators(z, case, rows):
    from .go2_robust_motor import validate_output

    gain = np.asarray(case['physical']['leg_gain'])
    _require(gain.shape==(4,) and ((gain>=.95)&(gain<=1.025)).all(), 'invalid actuator gain')
    g = np.tile(gain,3)
    servo = z['servo_gain']
    if np.any(gain!=1.):
        _require(servo.shape==(4,12) and (servo[:2]>0).all(), 'servo gain readback')
        _agree(servo[2:],servo[:2]*np.repeat(gain,3),'leg-major servo gain',rtol=1.e-6)
    else:
        _require(servo.shape==(0,12), 'unregistered gain change')
    writes, tr = z['write'], z['trace']
    size = len(rows)-1
    _require(tr.shape==(size,39) and writes.shape==(size,19), 'trace shape')
    force = writes[:,1]==0
    _require(force.any(), 'no leg force history')
    if 'robust_targets' in z:
        validate_output(z, dict(case,gain=g))
        q_des = z['robust_targets'][:,38:]
    else:
        # On bare D2 reconstruct the CTS request in joint-major order.
        rest = np.array([.1,-.1,.1,-.1,.8,.8,1.,1.,-1.5,-1.5,-1.5,-1.5])
        q_des = rest+.25*tr[:,27:][:,np.argsort(ORDER)]
        stride = z['stride_trace']
        if stride.size:
            updates = np.searchsorted(stride[:,0], np.arange(size), side='right')-1
            _require(stride[0,0]==0 and (np.diff(stride[:,0])>0).all(), 'invalid stride ticks')
            q_des += stride[updates,1:13]
    q, dq = rows[:-1,20:32], rows[:-1,32:44]
    demand = g*(20.*(q_des-q)-.5*dq)
    torque = np.clip(demand, np.clip(-23.5*(1+dq/30.),-23.5,0.), np.clip(23.5*(1-dq/30.),0.,23.5))
    _agree(tr[force,3:15], demand[force], 'joint-major PD gain', 4.e-6, 1.e-7)
    _agree(tr[force,15:27], torque[force], 'limited torque', 4.e-6, 1.e-7)
    _agree(writes[force,7:], torque[force][:,ORDER], 'actual leg torque', 4.e-6, 1.e-7)
    return dict(gain=gain.tolist(), force_ticks=int(force.sum()), position_ticks=int((~force).sum()),
                max_pd_error_nm=float(abs(tr[force,3:15]-demand[force]).max()))


def _arm(z, case, rows):
    from . import go2_compound_variation as variation
    from .go2_repair_sensing import arm_metrics
    info, failures = {}, []
    truth = z['e2_arm_truth']
    _agree(truth[1:,:12], z['arm_measured'], 'physics-boundary arm position')
    if z['arm_log'].size:
        ids = [j for j,n in enumerate(z['arm_joint_names']) if 'claw' not in n]
        _agree(truth[1:,12:],z['arm_log'][:,0,ids],'physics-boundary arm velocity')
        _agree(truth[0,:12],z['arm0'][ids],'arm clock initial position')
        if z['arm_dq0'].size:
            _agree(truth[0,12:],z['arm_dq0'],'arm clock initial velocity')
    if case['dynamic']:
        info.update(arm_metrics(z, case))
        _require(info['arm_hinges_speed_rad_s']>0. and info['arm_hinges_generalized_nm']>0.,
                 'no moving-arm motion or generalized force')
        _require(info['arm_hinges_servo_nm']<1.e-8 and info['arm_slide_servo_n']<1.e-8,
                 'servo opposed commanded arm motion')
    ok = variation._arm(z, case, rows, info)
    _require(ok is not None and info['arm_command_ok'] and info['arm_certificate_ok'] is not False,
             'uncertified or changed arm schedule')
    if case['pose']=='capture':
        _require(variation._capture(z, case, rows, info),'capture posture')
    for key in ('arm_violation_tick','arm_contact_tick'):
        if info.get(key) is not None:
            failures.append((info[key]+1,key))
    if not info['arm_path_ok']:
        failures.append((len(rows)-1,'arm_path'))
    return info, failures


def _force(z, case, rows):
    """Resolve a load-triggered pulse from the pre-write state, not from delivered sensors."""
    n = len(rows)-1
    pulses = [e for e in case['events'] if e['type']=='push']
    _require(len(pulses)<=1, 'multiple force events')
    measured = z['domain_force']
    if not pulses:
        _agree(measured,np.empty((0,4)),'unexpected force')
        return dict(force_tick=None, impulse_ns=0.), []
    p, start = pulses[0], pulses[0]['tick']
    _require(p['duration']==10 and p['reference']=='body_com' and p['frame']=='world'
             and p['axis'] in ('+x','-x','+y','-y') and p['trigger'] in (
                 'transfer','travel','middle','brake'), 'invalid world pulse')
    if p['trigger']=='transfer':
        up = (rows[:-1,10:14]<=5.) & (rows[1:,10:14]>5.)
        candidates = np.flatnonzero(up.any(1))+1
        candidates = candidates[(candidates>=start)&(candidates<p['end_search'])]
        if not candidates.size:
            _agree(measured,np.empty((0,4)),'force before actual transfer')
            return dict(force_tick=None, impulse_ns=0.), [(min(n,p['end_search']),'no_transfer')]
        start = int(candidates[0])
    impulse = (.1*p['acceleration_m_s2']*float(z['domain_mass'])
               if case['suite']=='E1' else p['impulse_ns'])
    indices = np.arange(start,min(start+10,n))
    xyz = np.zeros((len(indices),3))
    xyz[:,'xy'.index(p['axis'][1])] = np.sign(1 if p['axis'][0]=='+' else -1)*10*impulse
    _agree(measured,np.c_[indices,xyz],'force direction, magnitude or trigger tick',1.e-10)
    observed = float(.01*np.linalg.norm(measured[:,1:],axis=1).sum())
    info = dict(force_tick=start,force_axis=p['axis'], impulse_ns=observed,
                force_duration=len(measured),force_trigger=p['trigger'])
    return info, ([(n,'truncated_force')] if len(indices)<10 else [])


def _materials(z, case, rows):
    """Replay the moving footprints relative to the fixed plane, including recrossings."""
    size = len(rows)-1
    events = [e for e in case['events'] if e['type']=='boundary']
    _require(len(events)<=1 and size>0, 'invalid material trace')
    ground = z['e2_ground']
    _require(ground.shape==(size,4,3) and np.isfinite(ground).all(), 'missing reaction force')
    _agree(abs(ground[:,:,2]),rows[1:,10:14],'load feedback differs from raw ground force',2.e-5,2.e-6)
    mu = np.asarray(case['physical']['foot_friction'])
    _agree(z['mu'], mu, 'starting foot material', 1.e-7,1.e-6)
    material = np.tile(mu,(size,1))
    crossed = np.zeros_like(material,dtype=bool)
    if events:
        b = events[0]
        _require(b['frame']=='start' and b['trigger']=='measured_foot_projection'
                 and b['axis'] in 'WSAD', 'invalid boundary')
        xy = rows[:-1,44:56].reshape(-1,4,3)[:,:,:2]-rows[0,1:3]
        yaw = np.deg2rad(rows[0,6])
        angles = {'W':0.,'S':np.pi,'A':np.pi/2,'D':-np.pi/2}
        a = yaw+angles[b['axis']]
        crossed = xy @ np.array([np.cos(a),np.sin(a)]) >= b['distance_m']
        material = np.where(crossed,b['after_friction'],material)
    changed = np.r_[True,(np.diff(material,axis=0)!=0.).any(1)]
    expected = np.c_[np.flatnonzero(changed),material[changed]]
    _agree(z['e2_material'][:,0],expected[:,0],'foot friction transition timing')
    _agree(z['e2_material'][:,1:],expected[:,1:],'foot friction readback',1.e-7,1.e-6)
    loaded = abs(ground[:,:,2])>5.
    reached = crossed & loaded
    info = dict(material_changes=int(changed.sum()-1),
                changed_tick=int(np.flatnonzero(changed)[1]) if changed.sum()>1 else None,
                loaded_before=(loaded&~crossed).sum(0).tolist(), loaded_after=reached.sum(0).tolist(),
                peak_ground_shear_n=float(np.linalg.norm(ground[:,:,:2],axis=2).max()))
    if events and not (reached.any() and (loaded & ~crossed).any()):
        return info, [(size,'no_loaded_boundary')]
    return info, []


def domain_checks(z, condition):
    """Evidence mismatch raises. A physical miss remains a scored failure."""
    from .go2_robust_acceptance_trials import check_condition

    executed = json.loads(str(z['case']))
    check_condition(condition, executed)
    _require(executed['suite']==condition['suite'] and executed['group']==condition['group']
             and condition['physical']['terrain']=={'kind':'flat'}, 'wrong assay')
    rows = z['rows']
    _require(rows.ndim==2 and rows.shape[1]==59 and len(rows)>1 and np.isfinite(rows).all()
             and np.array_equal(rows[:,0],np.arange(len(rows))), 'incomplete raw timeline')
    info = dict(**_mass(z,condition),**_sensors(z,condition,rows),**_actuators(z,condition,rows))
    failures = []
    for verify in (_arm, _force, _materials):
        details, issues = verify(z, executed, rows)
        info.update(details)
        failures.extend(issues)
    if condition['suite']=='E4':
        n, phase = condition['n'], condition['phase']
        _require(n == condition['nominal_release']+2*phase, 'wrong release offset')
        if n<len(rows):
            loads = rows[n,10:14]
            feet = ['FL','FR','RL','RR']
            info.update(offset_ms=20*phase, released_at=n, release_loads_n=loads.tolist(),
                        release_support=[feet[i] for i in range(4) if loads[i]>5.])
    return info, sorted(failures)


def intervention(control, active, info):
    """Effect on the first completed step before feedback can react."""
    a, b = control['rows'], active['rows']
    p = info['force_tick']
    k = p if p is not None else info['changed_tick']
    _require(k is not None and k+1 < min(len(a),len(b)), 'missing stimulus')
    for field in ('stand','arm0','history0','mu','servo_gain','e2_centers','e2_principal'):
        _agree(control[field],active[field],'different start '+field)
    for field in ('rows','write','domain_sensed','e2_arm_sensed','sensor_timestamp'):
        _agree(control[field][:k+1],active[field][:k+1],'mismatched pre-stimulus '+field)
    end = min(len(a),len(b))-1
    _agree(a[:end+1,56:59],b[:end+1,56:59],'different command sequence')
    _agree(control['domain_gyro_noise'][:end+1],active['domain_gyro_noise'][:end+1],'unpaired noise')
    xy = (active['e2_ground'][:end,:,:2]-control['e2_ground'][:end,:,:2])
    delta = np.flatnonzero((xy!=0.).any((1,2)))
    _require(delta.size and delta[0]>=k, 'no measured material or force response')
    result = dict(prefix_ticks=k+1,first_shear_response=int(delta[0])+1,
                  peak_shear_delta_n=float(np.linalg.norm(xy,axis=2).max()))
    if p is not None:
        force = active['domain_force'][0,1:]
        dv = (b[k+1,14:17]-a[k+1,14:17]) @ (force/np.linalg.norm(force))
        _require(dv>0., 'no velocity response in requested direction')
        result['first_dv_m_s'] = float(dv)
    return result


def analyze(root, prior, batches, boot=True, worker=None):
    from .go2_robust_acceptance_trials import rescore

    plans = development(prior)
    output = []
    root = Path(root)
    work = root/(worker or 'domain')
    stand_path = work/'src/home_gait/loaded_stand.npz'
    with np.load(stand_path, allow_pickle=False) as data:
        stand = dict(data)
    for name in batches:
        file = work/'plans'/((worker or name)+'.json')
        cases = plans[name]
        registered = root/'domain/plans'/(name+'.json')
        _require(json.loads(file.read_text())==cases==json.loads(registered.read_text()),
                 'changed development input')
        digest = hashlib.sha256(file.read_bytes()).hexdigest()
        controls = {}
        for c in cases:
            trial = work/'results'/(c['name']+'.npz')
            result = rescore(trial,c,stand,'off')
            with np.load(trial,allow_pickle=False) as z:
                _require(json.loads(str(z['case']))==dict(c,boot=boot) and bool(z['boot'])==boot
                         and str(z['plan_hash'])==digest, 'executed a different plan')
                _require(result['independent']==boot and result['solver_free'], 'solver dependence')
                info, violations = domain_checks(z,c)
                if c['name'].endswith('-control'):
                    controls[c['family']] = trial
                elif c['family'] in controls:
                    with np.load(controls[c['family']],allow_pickle=False) as a:
                        info.update(intervention(a,z,info))
                output.append(dict(name=c['name'],sha256=hashlib.sha256(trial.read_bytes()).hexdigest(),
                                   plan=digest, physical=info, physical_violations=violations, motion=result))
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('prior',type=Path)
    parser.add_argument('--plan',action='store_true')
    parser.add_argument('--batch',nargs='+',choices=('nominal','com','loaded'),
                        default=['nominal','com','loaded'])
    parser.add_argument('--regular-boot', action='store_true')
    parser.add_argument('--worker', help='separate staged run directory under root, e.g. xd01')
    args = parser.parse_args()
    if args.plan:
        write_development(args.root,args.prior)
    else:
        rows = analyze(args.root,args.prior,args.batch,not args.regular_boot,args.worker)
        print(json.dumps(rows,indent=2,allow_nan=False))


if __name__=='__main__':
    main()
