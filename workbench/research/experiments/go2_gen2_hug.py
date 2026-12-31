"""Conservative finite cylinder screen for rigidly held public postures.

All distances in mm. A positive triangle bound separates either in radius
or along the cylinder axis. Contact is claimed only when the radial minimum
is attained inside the finite axial strip. Ambiguous samples stay unapproved.
"""
from functools import lru_cache
from hashlib import sha256
import csv
from xml.etree import ElementTree as ET
import numpy as np
from scipy.spatial.transform import Rotation

from .go2_gen2_payload import CENTERS, MODEL, _pose
from .go2_virtual_payload_geometry import hug_mount


@lru_cache(None)
def mesh(name):
    points,faces=[],[]
    for row in (MODEL.parent/name).read_text().splitlines():
        words=row.split()
        if words[:1]==["v"]:
            points.append(list(map(float,words[1:])))
        if words[:1]==["f"]:
            if len(words)!=4:
                raise ValueError("expected triangle mesh")
            faces.append([int(w.split("/")[0])-1 for w in words[1:]])
    return np.asarray(points)*1000.,np.asarray(faces)


def bounds(triangles, radius, half):
    """Per-link lower bound and a witness on an actual edge for intended contacts."""
    p=triangles[:,:,[0,2]]
    edge=np.roll(p,-1,axis=1)-p
    cross=edge[...,0]*p[...,1]-edge[...,1]*p[...,0]
    inside=(np.all(cross>=0,axis=1)|np.all(cross<=0,axis=1)) & (abs(cross.sum(1))>1e-10)
    t=np.clip(-(p*edge).sum(-1)/np.maximum(1.e-20,(edge*edge).sum(-1)),0.,1.)
    dist=np.linalg.norm(p+t[...,None]*edge,axis=-1)
    radial=np.where(inside,0.,dist.min(1))-radius
    y=triangles[:,:,1]
    axial=np.maximum(y.min(1),-y.max(1))-half
    gap=float(np.maximum(radial,axial).min())
    witness_y=y+t*(np.roll(y,-1,axis=1)-y)
    witness=float(np.min(dist[abs(witness_y)<=half],initial=np.inf)-radius)
    return gap,witness


def geometry(index, linear_mm=-20., roll_deg=-90., height_mm=200.):
    anchor=list(csv.DictReader(CENTERS.read_text().splitlines()))[index]
    angles=[float(anchor[k]) for k in ("q3_deg","q4_deg")]
    d=int(anchor["diameter_mm"])
    xy=[float(anchor[k]) for k in ("solver_x_mm","solver_y_mm")]
    root=ET.parse(MODEL)
    joints={j.find("child").get("link"):j for j in root.findall("joint")}
    mount=hug_mount(joints,angles,xy)
    pose={"base":(np.eye(3),np.zeros(3))}
    def fk(name):
        if name not in pose:
            joint=joints[name]
            a,p=fk(joint.find("parent").get("link"))
            b,t=_pose(joint)
            p=p+a@(1000*t)
            a=a@b
            if name=="housing":
                p=p+a[:,0]*linear_mm
            if name.endswith(("_hip","_thigh","_calf")):
                side=1 if name[1]=="L" else -1
                v={"hip":side*.1,"thigh":.8 if name[0]=="F" else 1.,"calf":-1.5}[name.split("_")[1]]
                axis=np.fromstring(joint.find("axis").get("xyz"),sep=" ")
                a=a@Rotation.from_rotvec(axis*v).as_matrix()
            if name=="wedge" or name.startswith("node"):
                v=roll_deg if name=="wedge" else angles[int(name[4:])//5]/5
                axis=np.fromstring(joint.find("axis").get("xyz"),sep=" ")
                a=a@Rotation.from_rotvec(axis*np.deg2rad(v)).as_matrix()
            pose[name]=(a,p)
        return pose[name]
    hand,point=fk("gripper_base")
    center=point+hand@mount
    gaps={}
    limits={}
    for name in ["plate","housing","wedge",*[f"node{i}" for i in range(10)],
                 "camera","gripper_claw_left","gripper_claw_right","gripper_base"]:
        a,p=fk(name)
        triangles=[]
        for collision in root.findall(f"./link[@name='{name}']/collision"):
            shape=collision.find("geometry/mesh")
            points,faces=mesh(shape.get("filename"))
            r,t=_pose(collision)
            local=points*np.fromstring(shape.get("scale","1 1 1"),sep=" ")
            world=(local@r.T+t*1000)@a.T+p
            triangles.append(((world-center)@hand)[faces])
        triangles=np.concatenate(triangles)
        gaps[name]=bounds(triangles,d/2,height_mm/2)
        limits[name]=dict(origin=((p-point)@hand).tolist(),rotation=(hand.T@a).tolist(),
                          radius=float(np.linalg.norm(triangles-((p-point)@hand-mount),axis=2).max()))
    body={}
    for link in root.findall("link"):
        name=link.get("name")
        if name in gaps:
            continue
        for collision in link.findall("collision"):
            primitive=collision.find("geometry")[0]
            if primitive.tag=="box":
                extent=np.linalg.norm(np.fromstring(primitive.get("size"),sep=" "))/2
            elif primitive.tag in ("sphere","cylinder"):
                extent=np.hypot(float(primitive.get("radius")),float(primitive.get("length",0))/2)
            else:
                raise ValueError("unverified geometry")
            a,p=fk(name)
            x,y,z=hand.T@(p+a@(_pose(collision)[1]*1000)-center)
            separation=np.hypot(max(0,np.hypot(x,z)-d/2), max(0,abs(y)-height_mm/2))
            body[name]=min(body.get(name,np.inf),separation-extent*1000)
    return dict(limits=limits,body=body,index=index,diameter=d,angles=angles,xy=xy,linear_mm=linear_mm,
                roll_deg=roll_deg,height_mm=height_mm,center=center.tolist(),axis=hand[:,1].tolist(),gaps=gaps)


def static_certificate(index=42, height_mm=200., ticks=320):
    """A constant path after attachment. No claim about approaching from Home."""
    from .go2_gen2_arm import diagnose
    from .go2_virtual_payload_geometry import geo
    a=geometry(index,height_mm=height_mm)
    angles,d,xy=a["angles"],a["diameter"],a["xy"]
    valid=[hit for hit in geo.forward(angles,d) if hit["preparation_passed"]
           and 0<=hit["mu_min"]<=.4 and hit["preparation_margin_mm"]>0
           and np.linalg.norm(np.subtract(hit["xy_mm"],xy))<.5]
    back=geo.inverse(xy,d)
    if len(valid)!=1 or not any(np.max(abs(np.subtract(b["q_deg"],angles)))<.25
                                and np.linalg.norm(np.subtract(b["xy_mm"],xy))<.5 for b in back):
        raise ValueError("unresolved hug branch")
    if not (min(angles)>=-180 and max(angles)<0 and xy[0]<=0<=xy[1] and 0<d<=1000):
        raise ValueError("unsupported anchor")
    q=np.r_[a["linear_mm"]*.001,np.deg2rad(a["roll_deg"]),np.deg2rad(angles)/5]
    guard=diagnose(1,paths_in={"held":np.tile(q,(3,1))})
    record=guard["paths"]["held"]
    if not all(record[k]["accepted"] for k in ("sim_samples","pilot_direct","legacy_segment")):
        raise ValueError("arm posture denied")
    r=d/2
    axis=np.asarray(a["axis"])
    floor=1000*guard["base_height_m"]+a["center"][2]-abs(axis[2])*height_mm/2-r*np.linalg.norm(axis[:2])
    gaps=a["gaps"]
    prox=min((f"node{i}" for i in range(5)),key=lambda k:gaps[k][1])
    distal=min((k for k in gaps if k.startswith("gripper") or k in {f"node{i}" for i in range(5,10)}),
               key=lambda k:gaps[k][1])
    clearance=min(min(a["body"].values())-20.,floor-20.,min(record["body_floor_min_mm"])-20.,
                  valid[0]["preparation_margin_mm"],record["legacy_segment"]["minimum_margin_m"]*1000,
                  *(g for k,(g,w) in gaps.items() if k not in (prox,distal)))
    if not clearance>0 or not all(-2.<=gaps[k][0]<=gaps[k][1]+1e-8 and gaps[k][1]<=2.
                                  for k in (prox,distal)):
        raise ValueError("unverified contact or clearance")
    path=np.tile(q,(ticks,1)).astype("<f8")
    return path,dict(model_sha256=sha256(MODEL.read_bytes()).hexdigest(),anchor_index=index,
                     diameter_mm=d,height_m=height_mm*.001,path_samples=ticks,
                     path_sha256=sha256(path.tobytes()).hexdigest(),preparation_pass=True,
                     continuous_3d_pass=True,q_deg=angles,xy_mm=xy,solver=valid[0],
                     contact_links=[prox,distal],contact_errors_mm=[[gaps[prox][1],gaps[distal][1]]]*ticks,
                     clearance_margin_mm=[float(clearance)]*ticks,scope="constant held pose, initial leg posture only")
