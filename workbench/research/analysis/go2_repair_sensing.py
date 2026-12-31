"""Audit physics-boundary arm histories and paired disturbances offline."""
import argparse
import json
from pathlib import Path

import numpy as np

from .go2_compound_audit import check_force, fingerprint
from .go2_compound_score import score
from .go2_compound_transitions import write_table
from .go2_compound_variation import variation


def arm_metrics(z, case):
    names = z['arm_joint_names'].tolist()
    arm = z['arm_log']
    ids = [i for i, name in enumerate(names) if 'claw' not in name]
    if ([names[i] for i in ids] != ['j_plate_housing', 'j_housing_wedge', 'j_wedge_node0',
                                    *[f'j_node{i}_node{i+1}' for i in range(9)]] or
            {n for n in names if 'claw' in n} != {'j_gripper_base_claw_left', 'j_gripper_base_claw_right'} or
            not case.get('release_arm_servo') or arm.shape != (len(z['rows'])-1,3,14) or not np.isfinite(arm).all()):
        raise ValueError('Incomplete arm boundary evidence')
    stats = {}
    for key, indices, unit, force in [('slide', ids[:1], 'm', 'n'), ('hinges', ids[1:], 'rad', 'nm'),
                                      ('claws', [i for i in range(14) if i not in ids], 'm', 'n')]:
        sample = arm[:,:,indices]
        # get_dofs_force is a generalized force. It is not a wrist force sensor.
        for measure, values, suffix in [('speed', sample[:,0], unit+'_s'),
                                        ('accel', np.diff(sample[:,0],axis=0)*100, unit+'_s2'),
                                        ('servo', sample[:,1], force), ('generalized', sample[:,2], force)]:
            stats[f'arm_{key}_{measure}_{suffix}'] = float(np.max(abs(values), initial=0.))
    if 'correction' not in case:
        return stats

    # Tick zero was sampled after settling. At t>0, use the completed step t-1
    # before the ideal arm overwrites both readings. The extra sensor delay is
    # shared with the legs. Rebuild all eight features independently of PPO.
    idx = np.maximum(0, z['draw_tick'].astype(int)-case.get('delay',0))
    q = np.vstack([z['arm0'][ids], z['arm_measured']])
    dq = np.vstack([z['arm_dq0'].reshape(1,12), arm[:,0,ids]])
    def group(values):
        v = values[idx]
        return np.c_[v[:,0]/.2, v[:,1], v[:,2:7].mean(1), v[:,7:12].mean(1)]
    expected = np.c_[group(q), group(dq)].astype(np.float32)
    actual = z['draw_obs'][:,-8:]
    np.testing.assert_allclose(actual, expected, rtol=0., atol=3.e-7)
    stats.update(arm_observation_error=float(abs(actual-expected).max()),
                 arm_observations=len(idx), arm_moving_observations=int((abs(actual[:,4:]).max(1)>1.e-3).sum()))
    if idx[-1] >= 60 and not stats['arm_moving_observations']:
        raise ValueError('Moving arm velocity was never delivered')
    return stats


def force_effect(a,b):
    """Compare the first perturbed step before feedback can change leg torque."""
    first = 100
    raw, pushed = a['rows'], b['rows']
    if a['domain_force'].size or b['domain_force'].shape != (10,4):
        raise ValueError('Expected one 10-tick pulse')
    for key in ('arm0','stand','mu','history0','servo_gain','domain_gyro_noise'):
        np.testing.assert_array_equal(a[key],b[key])
    np.testing.assert_array_equal(raw[:first+1],pushed[:first+1])
    np.testing.assert_array_equal(a['write'][:first+1],b['write'][:first+1])
    impulse = b['domain_force'][:,1:]
    np.testing.assert_array_equal(b['domain_force'][:,0],np.arange(first,first+10))
    unit = impulse[0]/np.linalg.norm(impulse[0])
    dv = (pushed[first+1,14:17]-raw[first+1,14:17]) @ unit
    d10 = (pushed[first+10,14:17]-raw[first+10,14:17]) @ unit
    delta = (pushed[first+10,1:4]-raw[first+10,1:4]) @ unit
    return dict(prefix_states=first+1,prefix_commands=first+1,first_step_projected_m_s=float(dv),
                end_projected_m_s=float(d10),end_projected_mm=float(1000*delta),
                requested_impulse_ns=float(.01*np.linalg.norm(impulse,axis=1).sum()),
                response_in_requested_direction=bool(dv>0.))


def compare(root):
    rows=[]
    pairs={}
    for c in json.loads((root/'plans/forcePair.json').read_text()):
        f=root/'results'/(c['name']+'.npz')
        d=score(f,c)
        with np.load(f,allow_pickle=False) as z:
            check_force(z,c,d)
            if c['dynamic']:
                arm_metrics(z,c)
        if not d['independent'] or not variation(f,c)['variation_ok']:
            raise ValueError('Invalid control or disturbance evidence')
        k = c['key']
        active = int(bool(c['push']))
        sig = {t:v for t,v in c.items() if t not in ('push','name')}
        entry=pairs.setdefault(k,{'sig':sig})
        if entry['sig']!=sig or active in entry:
            raise ValueError('Unmatched perturbation case')
        entry[active]=f
    if len(pairs)!=4:
        raise ValueError('Expected four complete pairs')
    for key, pair in pairs.items():
        with np.load(pair[0],allow_pickle=False) as a, np.load(pair[1],allow_pickle=False) as b:
            result=force_effect(a,b)
        rows.append(dict(key=key,dynamic=pair['sig']['dynamic'],**result,
                         unforced_sha256=fingerprint(pair[0]),forced_sha256=fingerprint(pair[1])))
        print(key,result)
    write_table(root/'checks/force_pairs.csv',rows)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    compare(**vars(p.parse_args()))
