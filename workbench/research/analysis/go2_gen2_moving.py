"""Physical arm replay checks. Net ground wrench is sampled at 100 Hz, not substep-integrated."""
from pathlib import Path
import json
import sys

import numpy as np
from scipy.spatial.transform import Rotation

from .go2_gen2_pair import GPU,NATIVE,require,digest,verify,write_json
from .go2_gen2_support import sphere_offsets
from .go2_gen2_calibration import verify_inertials
from ..experiments.go2_gen2_moving import schedule
from ..experiments.go2_gen2_arm_table import compile_table,apply,joint_series
from ..support.go2_gen2_calibration import moving_plans,passive_plans,segment_plans


def momenta(xyz,rotation,mass,tensors,dt=.01):
    """Linear and angular momentum at adjacent sample midpoints, fixed world origin."""
    v=np.diff(xyz,axis=0)/dt
    mid=.5*(xyz[:-1]+xyz[1:])
    change=rotation[1:]@rotation[:-1].swapaxes(-1,-2)
    omega=Rotation.from_matrix(change.reshape(-1,3,3)).as_rotvec().reshape(v.shape)/dt
    I=rotation@tensors@rotation.swapaxes(-1,-2)
    spin=(.5*(I[:-1]+I[1:])@omega[...,None])[...,0]
    p=mass[None,:,None]*v
    return np.c_[p.sum(1),(np.cross(mid,p)+spin).sum(1)]


def residual(z):
    mass=z["mass"].astype(float)
    links=z["links"].tolist()
    ids=[links.index(l+"_foot") for l in ("FL","FR","RL","RR")]
    points=z["poses"][:,:,ids,:].astype(float)+sphere_offsets(z,ids)
    points[...,2]=0.
    ground=z["rest"]
    out=[]
    for i,x in enumerate(z["poses"]):
        rot=Rotation.from_quat(z["quats"][i][...,[1,2,3,0]].reshape(-1,4)).as_matrix().reshape(*x.shape,3)
        xyz=x+(rot@z["centers"][...,None])[...,0]
        mom=momenta(xyz,rot,mass,z["tensors"])
        gravity=mass[:,None]*[0.,0.,-9.81]
        net=np.c_[ground[i].sum(1)+gravity.sum(0),
                  np.cross(points[i],ground[i]).sum(1)+np.cross(xyz,gravity).sum(1)]
        out.append(np.diff(mom,axis=0)/.01-net[1:-1])
    return np.asarray(out)


def stats(error):
    # Centre a nine-sample moving mean on each point with full support.
    smoothed=np.lib.stride_tricks.sliding_window_view(error,9,axis=0).mean(-1)
    return dict(rms=np.sqrt((error**2).mean(0)).tolist(),mean=error.mean(0).tolist(),
                smooth_rms=np.sqrt((smoothed**2).mean(0)).tolist(),
                smooth_force_peak_n=float(np.linalg.norm(smoothed[:,:3],axis=1).max()),
                smooth_moment_peak_nm=float(np.linalg.norm(smoothed[:,3:],axis=1).max()),
                smooth_peak=np.max(abs(smoothed),axis=0).tolist())


def rate_error(target, observed):
    """End-of-step joint rates before the next prescribed pose reset."""
    require(target.shape==observed.shape and target.ndim==2 and target.shape[1]==14
            and len(target)>0 and np.isfinite(target).all() and np.isfinite(observed).all(),
            "invalid joint rates")
    return dict(commanded_ticks=np.count_nonzero(target,axis=0).tolist(),
                opposite_ticks=np.sum(target*observed<0,axis=0).tolist(),
                rms=np.sqrt(np.mean((target-observed)**2,axis=0)).tolist())


def stroke_offset(loads,mass):
    """Signed Fz minus weight, including acceleration. Not a static verdict."""
    require(loads.ndim==3 and loads.shape[1:]==(4,3) and len(loads)>0
            and np.isfinite(loads).all() and np.isfinite(mass) and mass>0,"invalid stroke loads")
    fz=loads[:,:,2].astype(float).sum(1)-9.81*mass
    return dict(ticks=len(fz),mean_n=float(fz.mean()),peak_n=float(abs(fz).max()))


def encoder_contrast(q, measured, rates):
    """Compare only completed intervals, independently of the current policy."""
    def axes(x):
        return np.column_stack((x[:,:2],x[:,2:7].mean(1),x[:,7:12].mean(1)))
    count=min(len(q),len(measured))
    require(len(measured)==len(rates) and measured.shape[1]>=12 and rates.shape[1]>=12
            and count>1 and np.isfinite(measured).all() and np.isfinite(rates).all(),
            "encoder timeline")
    desired=np.diff(q[:count],axis=0)/.01
    logged=axes(rates[1:count].astype(float))
    observed=np.diff(axes(measured[:count].astype(float)),axis=0)/.01
    def summarize(v):
        return dict(rms=np.sqrt(np.mean((v-desired)**2,axis=0)).tolist(),
                    opposite=np.sum(v*desired<0,axis=0).tolist(),
                    peak=abs(v-desired).max(axis=0).tolist())
    return dict(intervals=len(desired),logged=summarize(logged),difference=summarize(observed))


def tracking(command, measured, reversal):
    """First half-excursion crossing per active axis, sampled before pose restoration."""
    arm = np.column_stack((measured[:,:2], measured[:,2:7].mean(1), measured[:,7:12].mean(1)))
    delta = command[reversal] - command[0]
    result = {}
    for i, name in enumerate(("linear_m", "roll_rad", "proximal_rad_per_node", "distal_rad_per_node")):
        if abs(delta[i]) < 1e-10:
            continue
        ref = (command[:,i]-command[0,i])/delta[i]
        actual = (arm[:,i]-command[0,i])/delta[i]
        expected = np.flatnonzero(ref >= .5)
        reached = np.flatnonzero(actual >= .5)
        arrived = int(reached[0]) if reached.size else None
        back = np.flatnonzero(actual < .5)
        if arrived is not None:
            back = back[back > arrived]
        result[name] = dict(
            target_delta=float(delta[i]), measured_at_reversal=float(arm[reversal,i]-command[0,i]),
            peak_fraction=float(actual.max()), max_error=float(abs(arm[:,i]-command[:,i]).max()),
            outward_lag_ticks=None if arrived is None else arrived-int(expected[0]),
            return_lag_ticks=None if arrived is None or not back.size else int(back[0]-expected[-1]-1),
            crossings=int(np.count_nonzero(np.diff(actual >= .5))))
    return result


def table_replay(z,case):
    """Compare analytic plate-frame trajectories against measured-pose efforts."""
    gravity,dynamic=compile_table(case["robot_xml"],z,z["q"])
    _,speed,accel=joint_series(z["q"])
    np.testing.assert_array_equal(speed,z["dq"])
    np.testing.assert_array_equal(accel,z["ddq"])
    plate=list(z["links"]).index("plate")
    results={}
    for i,mode in enumerate(case["modes"]):
        if mode=="restore":
            continue
        pose=Rotation.from_quat(z["pre_quat"][i,:,plate][:,[1,2,3,0]])
        effort=apply(gravity,pose.inv().apply([0.,0.,1.]))
        if mode!="gravity":
            effort+=dynamic
        if mode in ("viscous","friction","carriage","proximal"):
            effort+=speed*z["damping"]
        stop={"friction":14,"carriage":2,"proximal":7}.get(mode,0)
        if stop:
            effort[:,:stop]+=np.sign(speed[:,:stop])*z["frictionloss"][:stop]
        err=abs(effort-z["efforts"][i])
        np.testing.assert_allclose(effort,z["efforts"][i],atol=2.e-5,rtol=0.)
        results[mode]=dict(peak_by_joint=err.max(0).tolist(),
                           first_max_tick=int(err.max(1).argmax()),ticks=len(effort))
    return results


def inspect(root,registry,case):
    name=case["name"]
    passive=name.startswith("passive")
    segment=name.startswith("segment")
    job=root/("jobs-"+name+("13" if segment else "09" if passive else "06"))/"optimized"
    meta=verify(job)
    plan=registry/name/"plans/d2.json"
    require(meta["complete"] and meta["accepted"] and meta["executor"]["gpu_uuid"]==GPU
            and meta["inputs"]["cases"]["."]["sha256"]==digest(plan)
            and json.loads(plan.read_text())==[case],"wrong input")
    data=job/"work/trials"
    path=data/"results"/(name+".npz")
    require(NATIVE in json.loads((data/"engine.json").read_text()).values()
            and json.loads((data/"receipt.json").read_text())["files"]=={path.name:digest(path)},"unverified motion")
    with np.load(path) as archive:
        z=dict(archive)
    baseline=root/"jobs-empty01/optimized/work/trials/results/empty.npz"
    require(digest(baseline)=="39019c949bcb081ff53657362f7cb7a954431fbf787d00d76de61462757c49f9",
            "different unloaded inertial reference")
    with np.load(baseline) as reference:
        verify_inertials(z,reference,case)
    require(json.loads(str(z["case"]))==case and not z["attempts"].size
            and all(np.isfinite(a).all() for a in z.values() if a.dtype.kind=="f"),"invalid records")
    q,dq,ddq,spans=schedule(case)
    for field,expected in zip(("q","dq","ddq","spans"),(q,dq,ddq,spans)):
        np.testing.assert_array_equal(z[field],expected)
    np.testing.assert_array_equal(z["moving"],np.tile(np.any(dq,axis=1),(3,1)))
    require(z["rest"].shape==(3,len(q),4,3) and z["arm"].shape==(3,len(q),14),"wrong modes")
    if passive or segment:
        verify_passive(root,z,name)
    else:
        require(not np.any(z["efforts"][0]),"restore intervention")
    target=np.c_[q[:,:2],np.repeat(q[:,2:],5,axis=1),np.zeros((len(q),2))]
    errors=residual(z)
    out={}
    for i,mode in enumerate(case["modes"]):
        result=out[mode]=dict(mass=float(z["mass"].astype(float).sum()),
            settled_fz_n=float(z["rest"][i,case["settle"]-100:case["settle"],:,2].sum(1).mean()),
            effort_error=float(abs(z["efforts"][i]-z["servo_effort"][i]).max()),
            pre_motion=stats(errors[i,case["settle"]-101:case["settle"]-1]),paths={})
        for probe,(a,mid,b) in zip(case["moving_probes"],spans,strict=True):
            t=slice(a,b)
            result["paths"][probe["name"]]=dict(
                outward_fz=stroke_offset(z["rest"][i,a+1:mid+1],result["mass"]),
                return_fz=stroke_offset(z["rest"][i,mid+1:b],result["mass"]),
                outward_residual=stats(errors[i,a:mid]),return_residual=stats(errors[i,mid:b-1]),
                encoders=encoder_contrast(q[t],z["arm"][i,t],z["rates"][i,t]),
                tracking=tracking(q[t],z["arm"][i,t],mid-a),
                outward_rate=rate_error(dq[a:mid+1],z["rates"][i,a:mid+1]),
                return_rate=rate_error(dq[mid+1:b],z["rates"][i,mid+1:b]),
                settled_fz_n=float(z["rest"][i,b+50:b+150,:,2].sum(1).mean()),
                arm_error=abs(z["arm"][i,t]-target[t]).max(0).tolist(),
                excursion=np.ptp(z["arm"][i,t],axis=0).tolist(),
                contact_count=int(np.sum(z["bad_contact"][i,t])),
                min_fz=float(z["rest"][i,t,:,2].min()),
                peak_omega=float(np.linalg.norm(z["twist"][i,t,3:],axis=1).max()),
                moving=stats(errors[i,a-1:b-1]),reversal=stats(errors[i,mid-11:mid+10]),
                final_rest=stats(errors[i,b+49:b+149]))
        result["any_contact"]=bool(z["bad_contact"][i].any())
        result["min_load"]=float(z["rest"][i,:,:,2].min())
        result["min_after_settle_n"]=float(z["rest"][i,case["settle"]-100:,:,2].min())
    write_json(job.parent/"arm-table-replay.json",table_replay(z,case))
    write_json(job.parent/"moving.json",out)
    return out


def verify_passive(root,z,name):
    from xml.etree import ElementTree as ET
    from ..experiments.go2_gen2_inverse import InverseArm
    segment=name.startswith("segment")
    prior=name.replace("segment","passive",1) if segment else name.replace("passive","moving",1)
    job=root/("jobs-"+prior+("09" if segment else "06"))/"optimized"
    require(verify(job)["accepted"],"missing prior motion")
    data=job/"work/trials"
    path=data/"results"/(prior+".npz")
    require(digest(path)==json.loads((data/"receipt.json").read_text())["files"][path.name],
            "changed prior motion")
    with np.load(path) as earlier:
        length=len(earlier["q"])
        require(length==1619 and (len(z["q"])>length if segment else len(z["q"])==length),
                "different motion prefix")
        np.testing.assert_array_equal(z["q"][:length],earlier["q"])
        for field in ("poses","quats","rest","arm","efforts","servo_effort","twist","rates"):
            np.testing.assert_array_equal(z[field][0,:length],earlier[field][2])
    xml=json.loads(str(z["case"]))["robot_xml"]
    joints={j.get("name"):j for j in ET.fromstring(xml).findall("joint")}
    for key,attr in (("damping","damping"),("frictionloss","friction")):
        expected=[float(joints[n].find("dynamics").get(attr)) for n in z["arm_names"]]
        np.testing.assert_allclose(z[key],expected,rtol=1.e-6,atol=1.e-7)
    model=InverseArm(xml,z)
    require(np.all(abs(z["efforts"])<=model.bounds),"motor bounds")
    for i in (1,2):
        # Independent replay at every reversal and a regular sample of the rest.
        samples=np.unique(np.r_[np.arange(0,len(z["q"]),10),z["spans"].ravel()])
        for k in samples:
            v=z["dq"][k]
            tau,_=model.solve(z["pre_pose"][i,k],z["pre_quat"][i,k],v,z["ddq"][k],
                              root_omega=np.zeros(3),root_alpha=np.zeros(3),root_acc=np.zeros(3))
            expected=tau+v*z["damping"]
            limit=(2 if i==1 else 7) if segment else (0 if i==1 else 14)
            expected+=np.sign(v)*z["frictionloss"]*(np.arange(14)<limit)
            np.testing.assert_allclose(z["efforts"][i,k],expected,atol=1.e-9,rtol=0)


def paired(samples,passive=False,segment=False):
    """Compare equal postures after each return. Never apply the static gate in motion."""
    prefix="segment" if segment else "passive" if passive else "moving"
    modes=("inverse","viscous","friction") if passive else ("restore","gravity","inverse")
    paths={"axis-WQ","axis-WE","arm-four-quiet"}
    if segment:
        modes=("friction","carriage","proximal")
        paths.update(("axis-SQ","axis-SE"))
    ref=samples[prefix+"empty"]
    report={}
    for name,kg in ((prefix+"tip300",.3),(prefix+"tip1000",1.)):
        current=report[name]={}
        for mode in modes:
            a,b=samples[name][mode],ref[mode]
            require(abs(a["mass"]-b["mass"]-kg)<2e-6, "unmatched mass")
            require(set(a["paths"])==set(b["paths"])==paths,
                    "unpaired motion")
            err={"initial":a["settled_fz_n"]-b["settled_fz_n"]-9.81*kg}
            for key,x in a["paths"].items():
                require(set(x["tracking"])==set(b["paths"][key]["tracking"]) and
                        len(x["tracking"])==(4 if key=="arm-four-quiet" else 1), "missing axis")
                err[key]=x["settled_fz_n"]-b["paths"][key]["settled_fz_n"]-9.81*kg
            current[mode]=dict(
                hold_delta_error_n=err,
                within_force_tolerance=all(abs(v)<=max(.2,.05*9.81*kg) for v in err.values()),
                feet_loaded=min(a["min_after_settle_n"],b["min_after_settle_n"])>5.,
                arm_contact=a["any_contact"] or b["any_contact"],
                tracking_complete=all(track["crossings"]==2 and track["return_lag_ticks"] is not None
                    for run in (a,b) for path in run["paths"].values() for track in path["tracking"].values()))
    return report


def resistance_contrast(samples,segment=False):
    """No averaging between masses, paths, force and moment or reversal peaks."""
    rows=[]
    for name,item in samples.items():
        for path,base in item["friction" if segment else "inverse"]["paths"].items():
            for mode in (("carriage","proximal") if segment else ("viscous","friction")):
                other=item[mode]["paths"][path]
                def summary(x):
                    rms=x["moving"]["smooth_rms"]
                    reversal=x["reversal"]
                    return dict(force_rms_n=float(np.linalg.norm(rms[:3])),
                                moment_rms_nm=float(np.linalg.norm(rms[3:])),
                                reversal_force_peak_n=reversal["smooth_force_peak_n"],
                                reversal_moment_peak_nm=reversal["smooth_moment_peak_nm"])
                before,after=summary(base),summary(other)
                rows.append(dict(name=name,path=path,mode=mode,before=before,after=after,
                                 increased=[key for key in before if after[key]>before[key]]))
    return rows


if __name__=="__main__":
    root,registry=map(Path,sys.argv[1:3])
    samples={}
    requested=sys.argv[3:]
    passive=bool(requested and requested[0].startswith("passive"))
    segment=bool(requested and requested[0].startswith("segment"))
    if requested in (["passive"],["segment"]):
        requested=[]
    for c in (segment_plans if segment else passive_plans if passive else moving_plans)(registry):
        if not requested or c["name"] in requested:
            samples[c["name"]]=inspect(root,registry,c)
            print(c["name"],list(samples[c["name"]]))
    require(set(requested)==set(samples) if requested else len(samples)==3,"missing job")
    if len(samples)==3:
        prefix="segment" if segment else "passive" if passive else "moving"
        write_json(root/(prefix+"-paired.json"),paired(samples,passive,segment))
        if passive or segment:
            write_json(root/(prefix+"-contrast.json"),resistance_contrast(samples,segment))
