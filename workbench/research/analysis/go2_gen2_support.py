"""Check quasi-static support separately for each intervention and load."""
import json
from pathlib import Path
import sys
from xml.etree import ElementTree as ET
from scipy.spatial.transform import Rotation

import numpy as np

from .go2_gen2_calibration import body_properties, verify_load
from .go2_gen2_pair import GPU, NATIVE, require, digest, verify, write_json
from ..support.go2_gen2_calibration import support_plans

MODES = ("ideal", "restore", "internal")


def sphere_offsets(z, ids):
    """Map the URDF collision centre, not the joint origin, into world coordinates."""
    xml=ET.fromstring(json.loads(str(z["case"]))["robot_xml"])
    offsets=[]
    for idx in ids:
        name=z["links"][idx]
        shapes=xml.findall(f"./link[@name='{name}']/collision")
        require(len(shapes)==1 and shapes[0].find("geometry/sphere") is not None,
                "unsupported contact geometry")
        origin=shapes[0].find("origin")
        offsets.append(np.fromstring(origin.get("xyz"),sep=" "))
    q=z["quats"][:,:,ids,:]
    matrices=Rotation.from_quat(q[...,[1,2,3,0]].reshape(-1,4)).as_matrix().reshape(*q.shape[:-1],3,3)
    return (matrices@np.array(offsets)[...,None])[...,0]


def balance(z, *, link_origin=False):
    """On level ground, project the rotated spherical collision centres onto the plane."""
    m = z["mass"].astype(float)
    com, _ = body_properties(m, z["centers"], z["tensors"], z["poses"], z["quats"])
    names = z["links"].tolist()
    ids = [names.index(f+"_foot") for f in ("FL", "FR", "RL", "RR")]
    origin = z["poses"][:, :, names.index("base"), :].copy()
    origin[..., 2] = 0.
    feet = z["poses"][:, :, ids, :] - origin[:, :, None, :]
    if not link_origin:
        feet += sphere_offsets(z,ids)
    feet[..., 2] = 0.
    force = z["rest"]
    moments = np.cross(feet, force).sum(-2)
    required = np.cross(com-origin, [0., 0., m.sum()*9.81])
    return force.sum(-2), moments, required


def compare(z, ref, extra):
    force, moment, target = balance(z)
    f0, m0, t0 = balance(ref)
    _, uncorrected, _ = balance(z,link_origin=True)
    error = (force-f0).mean(1)[:, 2] - 9.81*extra
    total = force.mean(1)[:, 2] - 9.81*z["mass"].astype(float).sum()
    diff = (moment-m0).mean(1)
    expected = (target-t0).mean(1)
    threshold = max(.2, .05*9.81*extra)
    return [dict(foot_n=z["rest"][i,:,:,2].mean(0).tolist(),
                 contact=bool((z["rest"][i,:,:,2]>5).all()),
                 total_error_n=float(total[i]), delta_error_n=float(error[i]),
                 delta_pass=bool(abs(error[i])<=threshold),
                 support_delta_nm=diff[i].tolist(), expected_delta_nm=expected[i].tolist(),
                 link_origin_error_nm=(uncorrected-target)[i].mean(0).tolist(),
                 moment_error_nm=(moment-target)[i].mean(0).tolist(),
                 mean_horizontal_n=force[i,:,:2].mean(0).tolist(),
                 max_v=float(np.linalg.norm(z["samples"][i,:,:3],axis=1).max()),
                 max_omega=float(np.linalg.norm(z["samples"][i,:,3:],axis=1).max()))
            for i in range(len(force))]


def inspect(root, plans, *, hug=False):
    rows = {}
    for c in support_plans(hug=hug):
        name = c["name"]
        job = root/("jobs-"+name+("04" if hug else "03"))/"optimized"
        meta = verify(job)
        plan = plans/name/"plans/d2.json"
        require(meta["accepted"] and meta["complete"] and meta["executor"]["gpu_uuid"]==GPU
                and meta["inputs"]["cases"]["."]["sha256"]==digest(plan)
                and json.loads(plan.read_text())==[c], "mismatched experiment")
        trial = job/"work/trials"
        p = trial/"results"/(name+".npz")
        require(NATIVE in json.loads((trial/"engine.json").read_text()).values()
                and json.loads((trial/"receipt.json").read_text())["files"]=={p.name:digest(p)}, "runtime")
        with np.load(p) as archive:
            z = dict(archive)
        require(json.loads(str(z["case"]))==c and not z["attempts"].size
                and not z["force"].size and z["rest"].shape==(3,100,4,3)
                and all(np.isfinite(a).all() for a in z.values() if a.dtype.kind=='f'),"invalid records")
        np.testing.assert_allclose(z["materials"],.8,atol=1e-6)
        np.testing.assert_array_equal(z["after"],z["materials"])
        n = c["settle"]
        np.testing.assert_allclose(z["sim_time"],np.tile((1+np.arange(n))*.01,3))
        efforts = z["efforts"].reshape(3,n,14)
        require(not efforts[:2].any() and not z["stationary"][n:].any()
                and np.max(abs(efforts[2]))>0. and np.max(abs(efforts[2]))<=200., "arm intervention")
        q = z["arm_before"].reshape(3,n,14)
        after = z["arm_after"].reshape(3,n,14)
        np.testing.assert_allclose(q, np.broadcast_to(q[0,0],q.shape),atol=2e-6,rtol=0.)
        if name in ("supportempty", "supporthugzero"):
            ref=z
        # Inertia and link checks only. Mixing mode baselines invalidates force comparisons.
        verify_load(z,ref,c)
        rows[name] = {}
        for i,r in enumerate(compare(z,ref,c["expected"]["payload"]["mass_kg"])):
            if hug:
                from .go2_gen2_held import measured_geometry
                frames = z["held_samples"][i*n:(i+1)*n]
                r["held"] = measured_geometry(dict(z,held_samples=frames),dict(c,friction=[.8]))
            rows[name][MODES[i]]=dict(r,stationary_ticks=int(z["stationary"].reshape(3,n)[i].sum()),
                max_joint_drift=np.max(abs(after[i]-q[i]),axis=0).tolist(),
                mean_effort=efforts[i,-100:].mean(0).tolist())
    return rows


if __name__=="__main__":
    root, plans = map(Path,sys.argv[1:3])
    hug = sys.argv[3:]==["--held"]
    write_json(root/("support-held.json" if hug else "support-load.json"),inspect(root,plans,hug=hug))
