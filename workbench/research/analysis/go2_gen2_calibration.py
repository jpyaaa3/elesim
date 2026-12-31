"""Independent physical bookkeeping for unloaded and loaded static ensembles."""
import json
from pathlib import Path
import sys
from xml.etree import ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

from .go2_gen2_pair import GPU, NATIVE, require, digest, verify, write_json
from ..experiments.go2_gen2_payload import MODEL
from ..support.go2_gen2_calibration import calibration


def body_properties(mass, centers, tensors, poses, quats):
    """Total COM and central inertia in world axes at every measured posture."""
    m = np.asarray(mass,dtype=float)
    xyz = np.asarray(poses,dtype=float)
    shape = xyz.shape[:-1]
    require(shape[-1]==len(m) and (m>=0).all() and m.sum()>0,"body mass")
    rot = Rotation.from_quat(quats[..., [1,2,3,0]].reshape(-1,4)).as_matrix().reshape(*shape,3,3)
    parts = xyz + (rot @ centers[..., None])[...,0]
    mean = np.einsum("...ij,i->...j",parts,m)/m.sum()
    r = parts - mean[...,None,:]
    squares = r[...,None]*r[...,None,:]
    shift = np.eye(3)*np.sum(r*r,axis=-1)[...,None,None]-squares
    tensor = (rot @ tensors @ rot.swapaxes(-2,-1)+m[:,None,None]*shift).sum(-3)
    require(np.isfinite(mean).all() and np.isfinite(tensor).all(),"missing inertial data")
    return mean,tensor


def friction(z):
    mu = z["materials"]
    require(np.array_equal(mu,z["after"]), "uncommanded material change")
    x = z["positions"]
    fz = abs(z["reaction"][...,2])
    force = abs(z["force"][...,0])
    ratio = np.linalg.norm(z["reaction"][...,:2],axis=-1)/np.maximum(1.,fz)
    # Only report movement during continuous contact. The reference run at the
    # same coefficient provides a numerical repeatability check.
    displacement = np.linalg.norm(x[...,:2]-x[:,:1,:,:2],axis=-1)
    contact = np.minimum.accumulate(fz,axis=1)>5.
    delta = np.max(np.abs(z["initial_states"]-z["initial_states"][0]),axis=1)
    results = []
    for i,row in enumerate(mu):
        onset = []
        for leg in range(4):
            ids = np.flatnonzero((displacement[i,:,leg]>=.001) & contact[i,:,leg])
            if not len(ids):
                onset.append(None)
                continue
            k = int(ids[0])
            onset.append(dict(tick=k,applied_n=float(force[k,leg]),
                              ratio=float(ratio[i,k,leg]),normal_n=float(fz[i,k,leg])))
        results.append(dict(mu=row.tolist(),initial_max_delta=float(delta[i]),onset_1mm=onset,
                            peak_ratio=[float(np.max(ratio[i,:,k][contact[i,:,k]],initial=0.)) for k in range(4)]))
    return results


def friction_contrast(z):
    """Compare the same perturbation on each material with two reference repeats.

    Link center travel also includes foot rotation. Keep it separate from the
    tangential force ratio and do not call it contact-point slip.
    """
    rows=friction(z)
    require(len(rows)==6 and np.allclose(z["materials"],np.array(
        [.8,.8,.3,.55,.9,1.2])[:,None],atol=1.e-6,rtol=0.),"friction conditions")
    for key in ("initial_states","rest","positions","reaction"):
        x=z[key]
        require(np.isfinite(x).all() and np.array_equal(x[0],x[1]),"unmatched nominal repeat")
    require(np.all(z["initial_states"]==z["initial_states"][0]) and np.all(z["rest"]==z["rest"][0]),
            "different initial pose or load")
    ramp=np.repeat(np.arange(0.,101.,2.),3)
    force=np.zeros((len(ramp),4,3))
    force[:,:,0]=ramp[:,None]*[1,1,-1,-1]
    require(np.array_equal(z["force"],force),"excitation changed")
    normal=abs(z["reaction"][...,2])
    sustained=np.minimum.accumulate(normal,axis=1)>5.
    for i,row in enumerate(rows):
        common=sustained[0]&sustained[i]
        change=np.linalg.norm(z["reaction"][i,:,:,:2]-z["reaction"][0,:,:,:2],axis=-1)
        travel=np.linalg.norm(z["positions"][i,:,:,:2]-z["positions"][0,:,:,:2],axis=-1)
        row["tangent_delta_n"]=np.where(common,change,0.).max(0).tolist()
        row["center_delta_mm"]=(1000*np.where(common,travel,0.).max(0)).tolist()
        row["response_observed"]=bool(i>=2 and min(row["tangent_delta_n"])>0 and min(row["center_delta_mm"])>0)
    return rows


def verify_inertials(z, base, c):
    names = z["links"].tolist()
    require(names==base["links"].tolist() and len(names)==len(set(names)), "link mapping")
    index = names.index("gripper_base")
    mass = z["mass"].astype(float)
    extra = c["expected"]["payload"]["mass_kg"]
    expected = np.zeros_like(mass)
    expected[index] = extra
    np.testing.assert_allclose(mass-base["mass"],expected,atol=2e-6,rtol=0.)
    arm = [names.index(l.get("name")) for l in ET.parse(MODEL.parent/"arm.physics.urdf").findall("link")
           if l.find("inertial/mass") is not None]
    np.testing.assert_allclose(mass[arm].sum(),4.5+extra,atol=2e-5,rtol=0.)
    ref = c["expected"]["gripper_base"]
    np.testing.assert_allclose(z["centers"][index],ref["center_m"],atol=2e-7,rtol=0.)
    np.testing.assert_allclose(z["tensors"][index],ref["inertia_kg_m2"],atol=2e-9,rtol=2e-5)
    np.testing.assert_allclose(np.linalg.eigvalsh(z["live"][index]),
                               np.linalg.eigvalsh(ref["inertia_kg_m2"]),atol=2e-9,rtol=2e-5)
    for key in ("tensors","centers"):
        np.testing.assert_allclose(np.delete(z[key],index,0),np.delete(base[key],index,0),
                                   atol=2e-8,rtol=2e-5,equal_nan=False)
    return names,mass,arm,extra


def verify_load(z, base, c):
    names,mass,arm,extra = verify_inertials(z,base,c)
    mean,tensor = body_properties(mass,z["centers"],z["tensors"],z["poses"],z["quats"])
    load = abs(z["rest"][...,2])
    baseline = abs(base["rest"][...,2]).sum(-1).mean()
    error = load.sum(-1).mean(-1)-baseline-9.81*extra
    residual = load.sum(-1).mean(-1)-mass.sum()*9.81
    stable = (np.linalg.norm(z["samples"][...,:3],axis=-1)<=.02) & (
              np.linalg.norm(z["samples"][...,3:],axis=-1)<=.08)
    nominal = {l.get("name"):float(l.find("inertial/mass").get("value"))
               for l in ET.parse(MODEL).findall("link") if l.find("inertial/mass") is not None}
    discrepancy = {k:float(m-nominal.get(k,0.)) for k,m in zip(names,base["mass"].astype(float))
                   if abs(m-nominal.get(k,0.))>1.e-5}
    return dict(mass_kg=mass.sum(),upper_kg=mass[arm].sum(),engine_delta_kg=discrepancy,
                com_m=mean.mean(axis=(0,1)).tolist(),inertia=tensor.mean(axis=(0,1)).tolist(),
                foot_n=load.mean(axis=(0,1)).tolist(),force_error_n=error.tolist(),
                total_error_n=residual.tolist(),stable=bool(stable.all()),contact=bool((load>5).all()),
                force_pass=bool(np.all(abs(error)<=max(.2,.05*9.81*extra))),friction=friction(z) if z["force"].size else [])


def inspect(root,plans,suffix="01",*,hug=False):
    from ..support.go2_gen2_calibration import held
    data = {}
    for c in (held() if hug else calibration()):
        name = c["name"]
        job = root/("jobs-"+name+suffix)/"optimized"
        meta = verify(job)
        plan = plans/name/"plans/d2.json"
        require(meta["accepted"] and meta["executor"]["gpu_uuid"]==GPU
                and meta["inputs"]["cases"]["."]["sha256"]==digest(plan)
                and json.loads(plan.read_text())==[c], "mismatched experiment")
        trial = job/"work/trials"
        p = trial/"results"/(name+".npz")
        require(NATIVE in json.loads((trial/"engine.json").read_text()).values()
                and json.loads((trial/"receipt.json").read_text())["files"]=={p.name:digest(p)}, "runtime")
        with np.load(p) as archive:
            z = dict(archive)
        require(json.loads(str(z["case"]))==c and not z["attempts"].size,"wrong case")
        n = len(c["friction"])
        require(z["rest"].shape==(n,100,4,3) and z["reaction"].shape==((n,0) if hug else (n,153,4,3))
                and all(np.isfinite(a).all() for a in z.values() if a.dtype.kind=='f'),"incomplete observations")
        np.testing.assert_allclose(z["materials"],np.repeat(c["friction"],4).reshape(n,4),atol=1e-6)
        if name in ("empty","hugzero"):
            base=z
        data[name] = verify_load(z,base,c)
        if name=="empty":
            data[name]["friction_contrast"]=friction_contrast(z)
        if hug:
            from .go2_gen2_held import measured_geometry
            data[name]["held"]=measured_geometry(z,c)
            require(z["force"].size==0,"unexpected excitation")
            data[name]["measured_moment_nm"]=np.cross(
                z["poses"][:,:,[z["links"].tolist().index(f+"_foot") for f in ("FL","FR","RL","RR")]],
                z["rest"]).sum(-2).mean((0,1)).tolist()
    return data


if __name__=="__main__":
    root,plans = map(Path,sys.argv[1:3])
    if sys.argv[3:]==["--held"]:
        write_json(root/"held-load.json",inspect(root,plans,"02",hug=True))
    else:
        write_json(root/"static-load.json",inspect(root,plans))
