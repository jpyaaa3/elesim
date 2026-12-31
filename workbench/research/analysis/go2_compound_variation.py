"""Audit H/P/X perturbations independently of motion acceptance and policy timing.

Read one 100 Hz trial trace with variation(path). Missing measurements are None.
The push log verifies the requested wrench, not an accelerometer inference.
"""
from hashlib import sha256
import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

if __package__:
    from ..experiments import go2_compound_domains as domains
else:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"experiments"))
    import go2_compound_domains as domains


def _first(mask):
    indices = np.flatnonzero(mask)
    return int(indices[0]) if indices.size else None


def _digest(*arrays):
    h = sha256()
    for array in arrays:
        a = np.ascontiguousarray(array,dtype="<f8")
        h.update(str(a.shape).encode())
        h.update(a.tobytes())
    return h.hexdigest()


def _match(a,b,atol=1e-7):
    return np.shape(a)==np.shape(b) and bool(np.allclose(a,b,rtol=0,atol=atol))


def _sensor(z, case, rows, out):
    k = np.arange(len(rows))
    truth = np.c_[rows[:,1:4],np.deg2rad(rows[:,4:7]),rows[:,10:56]]
    expected = truth[np.maximum(0,k-case["delay"])].copy()
    if case["gyro_sigma"]:
        measured = z["domain_gyro_noise"]
        noise = np.random.default_rng(case["noise_seed"]).normal(
            0.,case["gyro_sigma"],(len(k),3))
        expected[:,13:16] += noise
        out.update(noise_sequence_ok=_match(measured,noise,0.),
                   noise_sha256=_digest(measured),gyro_noise_rms=float(np.sqrt(np.mean(measured**2))))
    out.update(delay_ticks=case["delay"],sensed_ok=None)
    if "domain_sensed" in z:
        sensed = z["domain_sensed"]
        out["sensed_ok"] = _match(sensed,expected)
        if sensed.shape==expected.shape:
            out.update(sensor_max_error=float(abs(sensed-expected).max()),
                       sensor_changed_ticks=int((abs(sensed-truth)>1e-7).any(1).sum()),
                       sensor_first_diff=_first((abs(sensed-expected)>1e-7).any(1)))
    return out["sensed_ok"] if out.get("noise_sequence_ok",True) else False


def _gain(z, case, rows, out):
    # Compare the measured PD demand, the speed limit and the actual writer.
    n = min(case["n"],len(z["trace"]))
    if not n or z["trace"].shape[1]!=39:
        return None
    tr = z["trace"][:n]
    leg = np.arange(12).reshape(3,4).T.ravel()
    rest = np.array([.1,-.1,.1,-.1,.8,.8,1.,1.,-1.5,-1.5,-1.5,-1.5])
    q, dq = rows[:n,20:32],rows[:n,32:44]
    original = 20*(rest+.25*tr[:,27:][:,np.argsort(leg)]-q)-.5*dq
    demand = case["gain"]*original
    tau = np.clip(demand,np.clip(23.5*(-1-dq/30),-23.5,0),np.clip(23.5*(1-dq/30),0,23.5))
    writes = z["write"][:n]
    out.update(gain=float(case["gain"]),gain_demand_err_nm=float(abs(demand-tr[:,3:15]).max()),
               gain_change_nm=float(abs(tr[:,3:15]-original).max()),
               gain_writer_error_nm=float(abs(writes[:,7:]-tau[:,leg]).max()))
    if "servo_gain" in z:
        observed=z["servo_gain"]
        out["servo_verified"]=observed.shape==(4,12) and np.allclose(
            observed[2:],case["gain"]*observed[:2],rtol=1e-6)
        if not out["servo_verified"]:
            return False
    return bool(_match(demand,tr[:,3:15],2e-6) and _match(tau,tr[:,15:27],2e-6)
                and _match(writes[:,7:],tau[:,leg],2e-6) and not writes[:,1].any()
                and out["gain_change_nm"]>0.)


def _push(z,case,rows,out):
    force = z["domain_force"]
    mass = float(z["domain_mass"])
    ticks = np.arange(100,110)
    out.update(push_ticks=len(force),push_verified=False,recovered_by_150=None,
               recovered_tick=None,recovery_after_push_s=None)
    if len(rows)<=110:
        return False
    direction = 1 if "Q" in case["key"] else -1
    rotation = Rotation.from_euler("xyz",rows[ticks,4:7],degrees=True)
    expected = rotation.apply([0.,direction*case["push"]*mass,0.])
    out["push_verified"] = (_match(mass,domains.NOMINAL_LIVE_KG,2e-5)
                            and _match(force,np.c_[ticks,expected],1e-6))
    out.update(push_scalar_impulse_ns=float(.01*np.linalg.norm(force[:,1:],axis=1).sum()),
               push_peak_tilt_deg=float(abs(rows[100:151,4:6]).max()))
    if len(rows)>150:
        # Command sign, on each nonzero axis. Keep the first instantaneous
        # return and the start of uninterrupted recovery separately.
        yaw = np.unwrap(np.deg2rad(rows[:,6]))
        a = .5*(yaw[:-1]+yaw[1:])
        dx,dy = np.diff(rows[:,1:3],axis=0).T
        velocity = 100*np.c_[dx*np.cos(a)+dy*np.sin(a),dy*np.cos(a)-dx*np.sin(a),np.diff(yaw)]
        cmd = rows[0,56:59]
        active = cmd!=0.
        if not active.any():
            raise ValueError("push trial has no motion command")
        good = ((velocity[:,active]*cmd[active])>0).all(1)
        interval = good[110:150]
        first = _first(interval)
        sustained = _first(np.logical_and.accumulate(interval[::-1])[::-1])
        out.update(direction_before_push=bool(good[99]),lost_direction_ticks=int((~good[100:150]).sum()),
                   first_recovery_tick=None if first is None else 111+first,
                   recovered_by_150=bool(interval[-1]),
                   recovered_tick=None if sustained is None else 111+sustained,
                   recovery_after_push_s=None if sustained is None else .01*(1+sustained),
                   direction_150_xyw=velocity[149].tolist())
    return out["push_verified"]


def _arm(z,case,rows,out):
    if "arm_target" not in z or "arm_measured" not in z:
        return None
    target, measured = z["arm_target"],z["arm_measured"]
    if len(target)!=len(rows)-1 or measured.shape!=(len(target),12):
        return False
    expected = np.array([domains.arm_target(case,k) for k in range(len(target))])
    err = abs(np.repeat(target,[1,1,5,5],axis=1)-measured)
    e4 = np.c_[err[:,:2],err[:,2:7].max(1),err[:,7:12].max(1)]
    ratio = (e4/domains.TRACKING).max(1)
    contacts = z["domain_contacts"]
    certified = None
    if case.get("dynamic") or case.get("pose")=="capture":
        certified = case["arm_certificate"]==domains.certify_arm()
    out.update(arm_certificate_ok=certified,arm_command_ok=_match(target,expected),
               arm_contacts=len(contacts),arm_contact_tick=int(contacts[0,0]) if len(contacts) else None,
               arm_error_max=e4.max(0).tolist(),arm_max_ratio=float(ratio.max()),
               arm_violation_tick=_first(ratio>1.),arm_tracking_ok=bool(ratio.max()<=1 and not len(contacts)))
    path_ok = out["arm_command_ok"] and certified is not False
    if case.get("dynamic"):
        n = case["n"]
        home, capture = (np.repeat(q,[1,1,5,5]) for q in (domains.HOME,domains.CAPTURE))
        tol = np.repeat(domains.TRACKING,[1,1,5,5])
        reached = _first((abs(measured-capture)<=tol).all(1))
        returned = (abs(measured-home)<=tol).all(1)
        first_home = None if reached is None else _first(returned & (np.arange(len(returned))>reached))
        out.update(capture_tick=reached,returned_home_tick=first_home,
                   arm_home_final100=bool(len(returned)>=n+220 and returned[-100:].all()))
        path_ok &= reached is not None and first_home is not None and out["arm_home_final100"]
    out["arm_path_ok"] = bool(path_ok)
    return out["arm_tracking_ok"] and out["arm_path_ok"]


def _capture(z,case,rows,out):
    keys = ("body","joints","rpy","feet")
    if any("capture_"+k not in z for k in keys):
        return None
    body, joints, tilt, feet = (z["capture_"+k] for k in keys)
    rpy = np.deg2rad(rows[:,4:7])
    rot = Rotation.from_euler("xyz",rpy).inv().as_matrix()
    world = rows[:,44:56].reshape(-1,4,3)
    local = np.einsum("tij,tfj->tfi",rot,world-rows[:,None,1:4])
    ok = (_match(rows[0,1:4],body) and _match(rows[0,20:32],joints) and _match(tilt,rpy[0])
          and _match(feet,local[0]) and _match(rows[0,10:14],z.get("capture_loads",rows[0,10:14])))
    held = ((rows[:,10:14]>5.).all(1) & (np.ptp(world[:,:,2],axis=1)<.01)
            & (abs(rpy[:,:2]).max(1)<=.06) & (np.linalg.norm(rows[:,14:17],axis=1)<.02)
            & (np.linalg.norm(rows[:,17:20],axis=1)<.08) &
            (abs(rows[:,20:32]-joints).max(1)<=np.deg2rad(3.)) &
            (np.linalg.norm(local[:,:,:2]-feet[:,:2],axis=2).max(1)<=.01) &
            (abs(rows[:,3]-body[2])<=.01) & (abs(rpy[:,:2]-tilt[:2]).max(1)<=np.deg2rad(1)))
    out.update(capture_reference_ok=ok,capture_reference_sha256=_digest(body,joints,tilt,feet),
               capture_loads_n=rows[0,10:14].tolist(), capture_stand_flags_ok=bool(np.array_equal(held,rows[:,9])),
               capture_final100=bool(len(rows)>=case["n"]+221 and held[-100:].all()))
    return ok and out["capture_stand_flags_ok"]


def _mass(z,case,out):
    # Reconstruct all expected masses independently from the immutable URDF.
    path = Path(__file__).resolve().parents[3]/"payload/data/models/assemblies/zed-mini/robot.physics.urdf"
    urdf = ET.parse(path)
    arm = domains._masses(ET.parse(path.with_name("arm.physics.urdf")))
    fraction = case.get('train_fraction',.05) if case.get('split')=='train' else .05
    delta = sum(arm.values())*fraction
    added = delta if case["domain"]=="H3" else 0.
    factors = ({k:1.+fraction for k in arm} if added else
               {"plate":1-delta/arm["plate"],"housing":1+delta/arm["housing"]})
    nominal = sum(domains._masses(urdf).values())
    domains._update_density(urdf,factors)
    measured = json.loads(str(z["domain_live_links"]))
    if not measured:
        return None
    model = dict(nominal_live_kg=domains.NOMINAL_LIVE_KG, nominal_urdf_kg=nominal,
                 expected_live_kg=domains.NOMINAL_LIVE_KG+added)
    try:
        domains._verify_mass(model,urdf,measured)
    except ValueError:
        return False
    x = {k:float(urdf.find(f"./link[@name='{k}']/inertial/origin").get("xyz").split()[0])
         for k in ("plate","housing")}
    shift = (measured["housing"]-arm["housing"])*(x["housing"]+domains.HOME[0]-x["plate"])
    out.update(upper_kg=sum(measured[k] for k in arm),
               upper_com_dx_m=0. if added else shift/sum(arm.values()),
               plate_kg=measured["plate"],housing_kg=measured["housing"])
    return _match(sum(measured.values()),float(z["domain_mass"]),2e-5)


def variation(file, registered=None):
    """Physical effect checks only. No substitution for the motion or final Stand gates."""
    with np.load(file,allow_pickle=False) as z:
        case,rows = json.loads(str(z["case"])),z["rows"]
        domain = case["domain"]
        training=case.get('split')=='train' and registered is not None
        if domain not in domains.DOMAINS and not (domain=='train' and training):
            raise ValueError(domain)
        if (len(rows)!=int(z["domain_ticks"]) or not np.isfinite(rows).all()
                or not np.array_equal(rows[:,0],np.arange(len(rows)))):
            raise ValueError("invalid physical sampling timeline")
        if registered is None:
            recorded = domains.domain_cases(case["path"],case["split"],[case["key"]],[domain])[0]
        else:
            if not training and not registered.get('condition','').startswith('N-'):
                raise ValueError('Expected an independent H/P/X registration')
            if any(case.get(k)!=v for k,v in registered.items()):
                raise ValueError('Different registered domain inputs')
            recorded = registered
        fields = ("pose","dynamic","mu","gain","delay","gyro_sigma","noise_seed","push","n")
        planned = all(case[k]==recorded[k] for k in fields)
        mu_ok = _match(z["mu"],np.full(4,.8*case["mu"]))
        out = dict(domain=domain,name=case["name"],key=case["key"],path=case["path"],
                   split=case["split"],parameters_ok=planned,mu_ok=mu_ok,mu=z["mu"].tolist(),
                   mass_kg=float(z["domain_mass"]) or None,
                   initial_sha256=_digest(rows[0,1:56],z["arm0"],z["stand"]),
                   initial_arm=z["arm0"].tolist(),initial_tilt_deg=rows[0,4:6].tolist(),
                   first_tilt_tick=_first((abs(rows[:,4:6])>10.).any(1)),
                   first_recovery_intervention=_first((rows[:,7:9]!=0).any(1)),
                   first_unloaded_tick=_first((rows[:,10:14]<=1.).all(1)),
                   fault=str(z["fault"]),ticks=len(rows)-1)
        if len(rows)>=10:
            lost = _first(np.lib.stride_tricks.sliding_window_view(
                rows[:,10:14].sum(1)<1.,10).all(1))
            out["support_failure_tick"] = None if lost is None else lost+9
        checks = [planned,mu_ok]
        if case["pose"]=="capture" or case["dynamic"] or domain in ("H3","H4"):
            checks.append(_arm(z,case,rows,out))
        if case["pose"]=="capture":
            checks.append(_capture(z,case,rows,out))
        if domain in ("H3","H4"):
            out["mass_ok"] = _mass(z,case,out)
            checks.append(out["mass_ok"])
        if case["delay"] or case["gyro_sigma"]:
            checks.append(_sensor(z,case,rows,out))
        if domain=="P3" or (case['split'] in ('train','blind') and case["gain"]!=1.):
            out["gain_ok"] = _gain(z,case,rows,out)
            checks.append(out["gain_ok"])
        if case["push"]:
            checks.append(_push(z,case,rows,out))
        elif len(z["domain_force"]):
            checks.append(False)
        bad = [(out.get(name),name) for name in ("first_tilt_tick","first_recovery_intervention","support_failure_tick",
                "arm_violation_tick","arm_contact_tick","sensor_first_diff") if out.get(name) is not None]
        if out["fault"]:
            bad.append((out["ticks"],out["fault"]))
        out["first_event"] = min(bad) if bad else None
        out["variation_ok"] = False if False in checks else None if None in checks else True
        return out


def compare_variations(a,b):
    """Check paired initial conditions and random draws without comparing policy responses."""
    left,right = variation(a),variation(b)
    if any(left[k]!=right[k] for k in ("domain","key","split")):
        raise ValueError("need a matched H/P/X condition")
    same_noise = None
    if left["domain"]=="P5":
        with np.load(a) as x,np.load(b) as y:
            size = min(len(x["domain_gyro_noise"]),len(y["domain_gyro_noise"]))
            same_noise = bool(size and np.array_equal(x["domain_gyro_noise"][:size],y["domain_gyro_noise"][:size]))
    return dict(same_start=left["initial_sha256"]==right["initial_sha256"],same_noise=same_noise,
                same_capture_ref=left.get("capture_reference_sha256")==right.get("capture_reference_sha256")
                if "capture_reference_sha256" in left else None)
