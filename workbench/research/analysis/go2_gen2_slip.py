"""Estimate integrated tangential motion at the bottom of a rolling spherical foot."""
import json
import sys
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

from .go2_gen2_pair import GPU, NATIVE, require, digest, verify, write_json
from .go2_gen2_calibration import friction_contrast
from ..support.go2_gen2_calibration import slip_plan, calibration


def bottom_motion(pos, q, offset, radius):
    require(pos.shape==(*q.shape[:-1],3) and q.ndim==4 and q.shape[-1]==4
            and np.isfinite(pos).all() and np.isfinite(q).all(), "invalid foot poses")
    np.testing.assert_allclose(np.linalg.norm(q,axis=-1),1.,atol=2e-5,rtol=0)
    R=Rotation.from_quat(q[..., [1,2,3,0]].reshape(-1,4)).as_matrix().reshape(*pos.shape,3)
    center=pos + R@np.asarray(offset)
    dr=R[:,1:]@R[:,:-1].swapaxes(-2,-1)
    theta=Rotation.from_matrix(dr.reshape(-1,3,3)).as_rotvec().reshape(center[:,1:].shape)
    return (np.diff(center,axis=1)+np.cross(theta,[0.,0.,-radius]))[...,:2]


def onset(displacement, normal, ratio, applied):
    require(displacement.shape==(len(normal),2) and normal.shape==ratio.shape==applied.shape
            and all(np.isfinite(x).all() for x in (displacement,normal,ratio,applied)), "trajectory")
    n=int(np.cumprod(normal>5).sum())
    step=np.linalg.norm(displacement[:n],axis=-1)
    speed=step/.01
    fast=speed>=.01
    active=np.flatnonzero(fast[:-2]&fast[1:-1]&fast[2:])
    def event(hits):
        if not hits.size:
            return None
        k=int(hits[0])
        return dict(tick=k, applied_n=float(applied[k]), traction=float(ratio[k]),
                    normal_n=float(normal[k]), speed_m_s=float(speed[k]))
    return dict(sustained=event(active), cumulative_mm=event(np.flatnonzero(step.cumsum()>=.001)),
                last_contact_tick=n-1 if n else None, peak_traction=float(ratio[:n].max(initial=0.)),
                total_mm=float(1000*step.sum()))


def load(root,plans,case,suffix):
    name=case["name"]
    job=root/("jobs-"+name+suffix)/"optimized"
    meta=verify(job)
    plan=plans/name/"plans/d2.json"
    require(meta["accepted"] and meta["complete"] and meta["executor"]["gpu_uuid"]==GPU
            and meta["inputs"]["cases"]["."]["sha256"]==digest(plan)
            and json.loads(plan.read_text())==[case],"mismatched experiment")
    trial=job/"work/trials"
    p=trial/"results"/(name+".npz")
    require(NATIVE in json.loads((trial/"engine.json").read_text()).values()
            and json.loads((trial/"receipt.json").read_text())["files"]=={p.name:digest(p)},"runtime")
    with np.load(p) as archive:
        z=dict(archive)
    require(not z["attempts"].size and json.loads(str(z["case"]))==case,"unexpected input")
    return z


def inspect(root,plans):
    c=slip_plan()
    z=load(root,plans,c,"05")
    base=load(root,plans,next(calibration()),"01")
    friction_contrast(z)
    for k in ("materials","after","force","rest","positions","reaction","initial_states"):
        require(np.array_equal(z[k],base[k]),"changed trajectory "+k)
    np.testing.assert_allclose(z["pre_materials"],.8,atol=1e-6)
    feet=("FL","FR","RL","RR")
    model=ET.fromstring(c["robot_xml"])
    for foot in feet:
        shapes=model.findall(f"./link[@name='{foot}_foot']/collision")
        require(len(shapes)==1 and float(shapes[0].find("geometry/sphere").get("radius"))==.022,"foot")
        np.testing.assert_allclose(np.fromstring(shapes[0].find("origin").get("xyz"),sep=" "),[-.002,0.,0.])
    pos=np.concatenate((z["foot_origin"][:,None],z["positions"]),axis=1)
    q=z["foot_quats"].reshape(6,154,4,4)
    require(np.array_equal(q[0],q[1]) and np.array_equal(pos[0],pos[1]),"repeat")
    motion=bottom_motion(pos,q,[-.002,0.,0.],.022)
    normal=z["reaction"][...,2]
    ratio=np.linalg.norm(z["reaction"][...,:2],axis=-1)/np.maximum(1.,normal)
    return [dict(mu=mu,feet={foot:onset(motion[i,:,j],normal[i,:,j],ratio[i,:,j],abs(z["force"][:,j,0]))
                               for j,foot in enumerate(feet)}) for i,mu in enumerate(c["friction"])]


if __name__=="__main__":
    root,plans=map(Path,sys.argv[1:3])
    write_json(root/"slip.json",inspect(root,plans))
