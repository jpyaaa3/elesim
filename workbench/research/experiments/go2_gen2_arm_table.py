"""Prescribed arm dynamics in plate axes for the offline walking runner.

Evaluate a known arm trajectory once per episode. Row k uses only incoming
configuration and backward differences through k. Gravity follows measured
plate attitude. As in the independent inverse probe, plate acceleration is
excluded. The plate wrench itself is never applied to the base.
"""
from xml.etree import ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

if __package__:
    from .go2_gen2_inverse import InverseArm
else:
    from go2_gen2_inverse import InverseArm


ARM_ORDER=["j_plate_housing","j_housing_wedge","j_wedge_node0"]+[
    f"j_node{j}_node{j+1}" for j in range(9)]+[
    "j_gripper_base_claw_left","j_gripper_base_claw_right"]


def joint_series(q):
    q=np.asarray(q,float)
    if q.ndim!=2 or q.shape[1]!=4 or not len(q) or not np.isfinite(q).all():
        raise ValueError("expected finite four-axis commands")
    target=np.c_[q[:,:2],np.repeat(q[:,2:],5,axis=1),np.zeros((len(q),2))]
    incoming=np.concatenate((target[:1],target[:-1]))
    dq=(target-incoming)/.01
    return incoming,dq,np.diff(dq,axis=0,prepend=dq[:1])/.01


def apply(matrix,vector):
    return np.einsum("...ij,...j->...i",matrix,vector)


def compile_table(xml,info,q):
    """Return a linear gravity map and motion-only effort in actuator order."""
    model=InverseArm(xml,info)
    incoming,dq,ddq=joint_series(q)
    if list(info["arm_names"])!=ARM_ORDER:
        raise ValueError("unexpected arm order")
    n=len(q)
    joints={j.find("child").get("link"):j for j in ET.fromstring(xml).findall("joint")}
    links=list(info["links"])
    frame={model.root:np.broadcast_to(np.eye(3),(n,3,3))}
    zero=np.zeros((n,3))
    omega,alpha,acc=({model.root:zero} for _ in range(3))
    offsets,axes,force,moment,first,total={},{},{},{},{},{}
    for i,k,d,axis,kind in model.edges:
        rec=joints[links[k]]
        origin=rec.find("origin")
        def attr(name):
            return np.fromstring(origin.get(name,"0 0 0") if origin is not None else "0 0 0",sep=" ")
        frame[k]=frame[i]@Rotation.from_euler("xyz",attr("rpy")).as_matrix()
        offset=apply(frame[i],attr("xyz"))
        if d is not None:
            axes[d]=apply(frame[k],axis)
            if kind=="prismatic":
                offset=offset+axes[d]*incoming[:,d,None]
            else:
                frame[k]=frame[k]@Rotation.from_rotvec(incoming[:,d,None]*axis).as_matrix()
        offsets[k]=offset
        w=omega[i]
        omega[k],alpha[k]=w,alpha[i]
        acc[k]=acc[i]+np.cross(alpha[i],offset)+np.cross(w,np.cross(w,offset))
        if d is not None:
            speed=axes[d]*dq[:,d,None]
            acceleration=axes[d]*ddq[:,d,None]
            if kind=="prismatic":
                acc[k]+=acceleration+2*np.cross(w,speed)
            else:
                omega[k]=w+speed
                alpha[k]=alpha[i]+acceleration+np.cross(w,speed)
        com=apply(frame[k],model.centers[k])
        inertia=frame[k]@model.inertia[k]@frame[k].swapaxes(1,2)
        total[k]=model.mass[k]
        first[k]=total[k]*com
        force[k]=total[k]*(acc[k]+np.cross(alpha[k],com)+np.cross(omega[k],np.cross(omega[k],com)))
        moment[k]=(apply(inertia,alpha[k])+np.cross(omega[k],apply(inertia,omega[k]))
                   +np.cross(com,force[k]))
    gravity=np.empty((n,model.n,3))
    dynamic=np.empty((n,model.n))
    for i,k,d,axis,kind in reversed(model.edges):
        if d is not None:
            slide=kind=="prismatic"
            gravity[:,d]=9.81*(total[k]*axes[d] if slide else np.cross(axes[d],first[k]))
            dynamic[:,d]=np.sum(axes[d]*(force[k] if slide else moment[k]),axis=1)
        if i!=model.root:
            total[i]+=total[k]
            first[i]+=first[k]+total[k]*offsets[k]
            force[i]+=force[k]
            moment[i]+=moment[k]+np.cross(offsets[k],force[k])
    if not np.isfinite(gravity).all() or not np.isfinite(dynamic).all():
        raise ValueError("invalid effort coefficients")
    return gravity,dynamic
