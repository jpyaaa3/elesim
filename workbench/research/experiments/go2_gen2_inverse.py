"""Internal joint effort for a prescribed arm. Offline calibration only.

Input poses and root twist/acceleration are in world axes, joint rates and
accelerations are relative, in arm_names order. Accelerations exclude gravity.
"""
from xml.etree import ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation


class InverseArm:
    def __init__(self, xml, info):
        links=list(info["links"])
        names=list(info["arm_names"])
        self.n=len(names)
        self.mass=np.asarray(info["mass"],float)
        self.centers=np.asarray(info["centers"],float)
        self.inertia=np.asarray(info["tensors"],float)
        self.root=links.index("plate")
        self.edges=[]
        self.bounds=np.full(self.n,np.nan)
        joints=ET.fromstring(xml).findall("joint")
        reached={self.root}
        for parent in self._walk(joints,links,reached,names):
            self.edges.append(parent)
        if len(set(names))!=len(names) or not np.isfinite(self.bounds).all():
            raise ValueError("unmapped arm DOFs")

    def _walk(self, joints, links, reached, names):
        pending=[self.root]
        while pending:
            i=pending.pop()
            for j in joints:
                if j.find("parent").get("link")!=links[i]:
                    continue
                k=links.index(j.find("child").get("link"))
                if k in reached:
                    raise ValueError("not a tree")
                reached.add(k)
                pending.append(k)
                kind=j.get("type")
                if kind=="fixed":
                    yield i,k,None,None,kind
                    continue
                if kind not in ("prismatic","revolute"):
                    raise ValueError(kind)
                d=names.index(j.get("name"))
                self.bounds[d]=float(j.find("limit").get("effort"))
                axis=np.fromstring(j.find("axis").get("xyz"),sep=" ")
                if not np.isclose(np.linalg.norm(axis),1.):
                    raise ValueError("axis length")
                yield i,k,d,axis,kind

    def solve(self, xyz, wxyz, dq, ddq, *, root_omega, root_alpha, root_acc):
        if np.shape(dq)!= (self.n,) or np.shape(ddq)!=(self.n,):
            raise ValueError("joint order")
        xyz=np.asarray(xyz,dtype=float)
        rot=Rotation.from_quat(wxyz[:,[1,2,3,0]]).as_matrix()
        com=(rot@self.centers[...,None])[...,0]
        inertia=rot@self.inertia@rot.swapaxes(1,2)
        omega,alpha,acc=(np.zeros_like(xyz,dtype=float) for _ in range(3))
        omega[self.root]=root_omega
        alpha[self.root]=root_alpha
        acc[self.root]=root_acc
        axes=np.zeros((self.n,3))
        for i,k,d,local,kind in self.edges:
            r=xyz[k]-xyz[i]
            w=omega[i]
            acc[k]=acc[i]+np.cross(alpha[i],r)+np.cross(w,np.cross(w,r))
            omega[k]=w
            alpha[k]=alpha[i]
            if d is None:
                continue
            axes[d]=rot[k]@local
            v=axes[d]*dq[d]
            a=axes[d]*ddq[d]
            if kind=="prismatic":
                acc[k]+=a+2.*np.cross(w,v)
            else:
                omega[k]+=v
                alpha[k]+=a+np.cross(w,v)
        a=acc+np.cross(alpha,com)+np.cross(omega,np.cross(omega,com))
        force=self.mass[:,None]*(a+[0.,0.,9.81])
        moment=((inertia@alpha[...,None])[...,0]+np.cross(omega,(inertia@omega[...,None])[...,0])
                +np.cross(com,force))
        tau=np.zeros(self.n)
        for i,k,d,_,kind in reversed(self.edges):
            if d is not None:
                tau[d]=axes[d]@(force[k] if kind=="prismatic" else moment[k])
            force[i]+=force[k]
            moment[i]+=moment[k]+np.cross(xyz[k]-xyz[i],force[k])
        if not np.all(np.isfinite(tau)&(abs(tau)<=self.bounds)):
            raise ValueError("out of bounds arm support")
        # Plate load is a diagnostic, never an extra applied wrench.
        return tau,np.r_[force[self.root],moment[self.root]]
