"""Check independent H/P/X instrumentation against known, synthetic 100 Hz data."""
import json

import numpy as np
import pytest

from workbench.research.analysis import go2_compound_variation as v


def _trial(domain):
    case = v.domains.domain_cases("B","dev",["WQ"],[domain])[0]
    rows = np.zeros((501,59))
    rows[:,0] = np.arange(501)
    rows[:,1] = np.arange(501)*.008
    rows[:,6] = np.arange(501)*.1
    rows[:,10:14] = 45
    rows[:280,56:59] = [.8,0.,.8]
    return case,dict(case=json.dumps(case),rows=rows,mu=np.full(4,.8*case["mu"]),domain_ticks=len(rows),
                     domain_mass=0.,domain_contacts=np.empty((0,3)),arm0=np.zeros(12),stand=np.zeros(12),
                     domain_force=np.empty((0,4)),fault="")


@pytest.mark.parametrize("domain",["P4","P5"])
def test_sensor_tamper_and_missing_evidence(tmp_path,domain):
    case,z = _trial(domain)
    rows = z["rows"]
    signal = np.c_[rows[:,1:4],np.deg2rad(rows[:,4:7]),rows[:,10:56]]
    measured = signal[np.maximum(0,np.arange(len(rows))-case["delay"])]
    if domain=="P5":
        noise = np.random.default_rng(case["noise_seed"]).normal(0.,case["gyro_sigma"],(501,3))
        z["domain_gyro_noise"] = noise
        measured[:,13:16] += noise
    path = tmp_path/"raw.npz"
    np.savez(path,**z)
    assert v.variation(path)["variation_ok"] is None
    z["domain_sensed"] = measured.copy()
    np.savez(path,**z)
    result = v.variation(path)
    assert result["variation_ok"] and result["sensor_changed_ticks"]>=500
    z["domain_sensed"][73,11] += .01
    np.savez(path,**z)
    result = v.variation(path)
    assert not result["variation_ok"] and result["sensor_first_diff"]==73


def test_force_recovery_and_truncated_pulse(tmp_path):
    case,z = _trial("P6")
    ticks = np.arange(100,110)
    mass = z["domain_mass"] = v.domains.NOMINAL_LIVE_KG
    a = np.deg2rad(z["rows"][ticks,6])
    z["domain_force"] = np.c_[ticks,mass*case["push"]*np.c_[-np.sin(a),np.cos(a),np.zeros(10)]]
    path = tmp_path/"p.npz"
    np.savez(path,**z)
    info = v.variation(path)
    assert info["push_verified"] and info["recovered_by_150"]
    assert info["push_scalar_impulse_ns"]==pytest.approx(.1*.3*mass)
    z["rows"][149:151,1] = 1.
    z["domain_force"] = z["domain_force"][:-1]
    np.savez(path,**z)
    info = v.variation(path)
    assert not info["push_verified"] and not info["recovered_by_150"]


def test_dynamic_arm_path_is_measured_before_reapplication(tmp_path):
    case,z = _trial("H2")
    target = np.array([v.domains.arm_target(case,k) for k in range(500)])
    z.update(arm_target=target,arm_measured=np.repeat(target,[1,1,5,5],axis=1))
    path = tmp_path/"h.npz"
    np.savez(path,**z)
    info = v.variation(path)
    assert info["arm_path_ok"] and info["arm_home_final100"]
    z["arm_measured"][43,3]+=.016
    z["domain_contacts"] = np.array([[42,3,40]])
    np.savez(path,**z)
    info = v.variation(path)
    assert not info["arm_tracking_ok"] and info["arm_violation_tick"]==43
    assert info["first_event"]==(42,"arm_contact_tick")


def test_foot_friction_and_independent_initial_state(tmp_path):
    _,z = _trial("P1")
    left,right = tmp_path/"a.npz",tmp_path/"b.npz"
    np.savez(left,**z)
    assert v.variation(left)["variation_ok"]
    z["rows"][0,12] += .1
    z["mu"][2] += .01
    np.savez(right,**z)
    assert not v.compare_variations(left,right)["same_start"]
    assert not v.variation(right)["variation_ok"]
