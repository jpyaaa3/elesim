"""Post-physics finite cylinder bounds for rigid, constant arm poses on flat ground."""
from hashlib import sha256
import numpy as np
from scipy.spatial.transform import Rotation
from .go2_gen2_pair import require
from ..experiments.go2_gen2_hug import geometry
from ..experiments.go2_gen2_payload import MODEL
from ..experiments.go2_virtual_payload_geometry import hug_mount
from xml.etree import ElementTree as ET


def measured_geometry(z,c):
    return evaluate_frames(z, c, len(c["friction"])*c["settle"])


def walking_geometry(z, c):
    """Check all 100 Hz samples, including settling and the final post-step pose."""
    n = c.get("settle",180) + c["n"] + c["tail"] + 1
    cfg = c["gen2_carry"]
    approval = cfg["certificate"]
    from ..experiments.go2_gen2_carry import commanded_path
    path = commanded_path(c)
    require(path.shape == (n,4) and approval["path_samples"] == n
            and sha256(path.tobytes()).hexdigest() == approval["path_sha256"]
            and approval["model_sha256"] == sha256(MODEL.read_bytes()).hexdigest()
            and approval["continuous_3d_pass"] is True and approval["preparation_pass"] is True,
            "different held trajectory")
    require(len(z["write"]) == c["n"]+c["tail"] and not str(z["fault"])
            and np.array_equal(z["held_ticks"],np.arange(n)-c.get("settle",180)),
            "incomplete walking timeline")
    result = evaluate_frames(z, cfg, n, walking=True, targets=path)
    failure = result["first_bad_sample"]
    result["first_bad_tick"] = None if failure is None else failure-c.get("settle",180)
    return result


def evaluate_frames(z,c,n,*,walking=False,targets=None):
    labels=z["links"].tolist()
    frames=z["held_samples"]
    require(len(labels)==len(set(labels)) and frames.shape==(n,14+7*len(labels))
            and np.isfinite(frames).all(), "held timeline")
    arm=frames[:,:14]
    target=c["static_pose"]
    expected=np.r_[target[:2],np.repeat(target[2:],5),0.,0.]
    model = ET.parse(MODEL)
    require({link.get("name") for link in model.findall("link") if link.findall("collision")}
            <= set(labels), "missing collision body")
    require(z["arm_joint_names" if walking else "arm_names"].tolist()==[j.get("name") for j in model.findall("joint")
                                     if j.get("name").startswith("j_") and j.get("type")!="fixed"], "arm order")
    if targets is not None:
        expected=np.c_[targets[:,:2],np.repeat(targets[:,2:],5,axis=1),np.zeros((n,2))]
    error=np.max(abs(arm-expected),axis=0)
    xyz=frames[:,14:14+3*len(labels)].reshape(len(frames),-1,3)*1000
    quat=frames[:,14+3*len(labels):].reshape(len(frames),-1,4)
    require(np.max(abs(np.linalg.norm(quat,axis=2)-1.)) < 1.e-4, "invalid link orientations")
    rotations=Rotation.from_quat(quat[:,:,[1,2,3,0]].reshape(-1,4)).as_matrix().reshape(len(frames),-1,3,3)
    hand=labels.index("gripper_base")
    R=rotations[:,hand]
    approval=c["certificate"]
    # Bound carriage motion from the start used to certify this grasp. The
    # 100 mm stroke starts at -2 mm instead of the previous -20 mm.
    ref=geometry(approval["anchor_index"],linear_mm=1000*target[0],
                 height_mm=approval["height_m"]*1000)
    gaps={}
    for name,lim in ref["limits"].items():
        link=labels.index(name)
        rel=np.einsum("tji,tj->ti",R,xyz[:,link]-xyz[:,hand])
        rot=R.transpose(0,2,1)@rotations[:,link]
        # Triangle inequality bounds the transport of every vertex and interior point.
        shift=np.linalg.norm(rel-lim["origin"],axis=1)+lim["radius"]*np.linalg.norm(
              rot-lim["rotation"],axis=(1,2),ord=2)
        lo,hi=ref["gaps"][name]
        gaps[name]=(lo-shift,hi+shift)
    contacts=approval["contact_links"]
    errors=np.stack([np.maximum(-gaps[k][0],gaps[k][1]) for k in contacts],axis=-1)
    extra=np.minimum.reduce([pair[0] for k,pair in gaps.items() if k not in contacts])
    joints={j.find("child").get("link"):j for j in ET.parse(MODEL).findall("joint")}
    center=xyz[:,hand]+R@hug_mount(joints,ref["angles"],ref["xy"])
    axis=R[:,:,1]
    floor=center[:,2]-abs(axis[:,2])*ref["height_mm"]/2-np.linalg.norm(axis[:,:2],axis=1)*ref["diameter"]/2
    body=[]
    for name,j in enumerate(labels):
        if j in ref["limits"]:
            continue
        for collision in model.findall(f"./link[@name='{j}']/collision"):
            primitive=collision.find("geometry")[0]
            tag=collision.find("origin")
            offset=np.zeros(3) if tag is None else np.fromstring(tag.get("xyz","0 0 0"),sep=" ")*1000
            if primitive.tag=="box":
                extent=500*np.linalg.norm(np.fromstring(primitive.get("size"),sep=" "))
            else:
                require(primitive.tag in ("cylinder","sphere"),"unregistered primitive")
                extent=1000*np.hypot(float(primitive.get("radius")),float(primitive.get("length",0))/2)
            relative=np.einsum("tji,tj->ti",R,xyz[:,name]+rotations[:,name]@offset-center)
            radial=np.linalg.norm(relative[:,[0,2]],axis=1)-ref["diameter"]/2
            axial=abs(relative[:,1])-ref["height_mm"]/2
            body.append(np.hypot(radial.clip(min=0),axial.clip(min=0))-extent)
    body=np.minimum.reduce(body)
    bad={"contact":errors.max(1)>2, "other":extra<=0, "body":body<=20, "floor":floor<=20,
         "arm":np.any(abs(arm-expected)>np.r_[.001,np.full(13,.015)],axis=1)}
    ids=np.flatnonzero(np.logical_or.reduce(list(bad.values())))
    out=dict(contact_worst_mm=errors.max(0).tolist(),other_min_mm=float(extra.min()),
             floor_min_mm=float(floor.min()),body_min_mm=float(body.min()),arm_error=error.tolist(),
             bounded=not len(ids))
    if walking:
        out.update(first_bad_sample=int(ids[0]) if len(ids) else None,
                   violations={key:int(mask.sum()) for key,mask in bad.items()})
    return out
