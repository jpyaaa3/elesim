"""Offline static limit of an arm released for one instant from rest.

The base is fixed for this calculation. This excludes contact compliance,
velocity, joint-limit impulses and damping. No state or actuator is written.
"""
from pathlib import Path
import json
import sys
from xml.etree import ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

from .go2_gen2_pair import require, write_json
from .go2_gen2_support import balance


def jacobians(xml, names, links, pos, R, centers):
    joints = ET.fromstring(xml).findall("joint")
    incoming = {j.find("child").get("link"): j for j in joints}
    require(len(incoming)==len(joints), "ambiguous joint tree")
    lin = np.zeros((len(links),3,len(names)))
    ang = np.zeros_like(lin)
    seen = set()
    for i,link in enumerate(links):
        visited=set()
        while link in incoming:
            require(link not in visited, "cyclic tree")
            visited.add(link)
            joint=incoming[link]
            name=joint.get("name")
            if name in names:
                seen.add(name)
                a=names.index(name)
                child=links.index(link)
                axis=R[child]@np.fromstring(joint.find("axis").get("xyz"),sep=" ")
                require(np.isclose(np.linalg.norm(axis),1.), "bad axis")
                if joint.get("type")=="prismatic":
                    lin[i,:,a]=axis
                else:
                    require(joint.get("type")=="revolute", "unexpected joint")
                    ang[i,:,a]=axis
                    lin[i,:,a]=np.cross(axis,centers[i]-pos[child])
            link=joint.find("parent").get("link")
    require(seen==set(names), "unresolved joint")
    return lin,ang


def instantaneous(mass, inertia, offsets, lin, ang, effort=None):
    """Return internal static gravity load and change in ground wrench."""
    g=9.81
    mlin=lin*mass[:,None,None]
    spin=inertia@ang
    M=np.einsum("iaj,iak->jk",lin,mlin)+np.einsum("iaj,iak->jk",ang,spin)
    require(np.isfinite(M).all() and np.linalg.eigvalsh(M).min()>0.,"singular mass matrix")
    hold=g*mlin[:,2,:].sum(axis=0)
    acc=np.linalg.solve(M,(0. if effort is None else effort)-hold)
    force=mlin@acc
    moment=np.cross(offsets,force)+spin@acc
    return hold,np.r_[force.sum(0),moment.sum(0)]


def estimate(z, i=0):
    xml=json.loads(str(z["case"]))["robot_xml"]
    names=[j.get("name") for j in ET.fromstring(xml).findall("joint")
           if j.get("name").startswith("j_") and j.get("type")!="fixed"]
    if "arm_names" in z:
        require(z["arm_names"].tolist()==names,"arm order")
    links=z["links"].tolist()
    xyz=z["poses"][i,-1].astype(float)
    rot=Rotation.from_quat(z["quats"][i,-1][:,[1,2,3,0]]).as_matrix()
    centers=xyz+(rot@z["centers"][...,None])[...,0]
    inertia=rot@z["tensors"]@rot.swapaxes(-2,-1)
    lin,ang=jacobians(xml,names,links,xyz,rot,centers)
    origin=xyz[links.index("base")].copy()
    origin[2]=0.
    mass=z["mass"].astype(float)
    effort=z["efforts"].reshape(3,-1,len(names))[i,-1] if "efforts" in z else None
    hold,change=instantaneous(mass,inertia,centers-origin,lin,ang,effort)
    f,m,t=balance(z)
    error=np.r_[f[i].mean(0)-[0.,0.,mass.sum()*9.81],(m[i]-t[i]).mean(0)]
    return dict(hold=hold.tolist(),predicted=change.tolist(),observed=error.tolist(),
                unexplained=(error-change).tolist(),
                effort_error=None if effort is None else (effort-hold).tolist())


if __name__=="__main__":
    root=Path(sys.argv[1])
    data={}
    for label in sys.argv[2:]:
        path=root/("jobs-"+label)/"optimized/work/trials/results"/(label[:-2]+".npz")
        with np.load(path) as a:
            z=dict(a)
        for i in range(3 if "efforts" in z else 1):
            r=estimate(z,i)
            data[label+"-"+str(i)]=r
            print(label,i,np.round([np.array(r[k])[2:5] for k in ("predicted","observed","unexplained")],4).ravel())
    write_json(root/("arm-inertia-"+sys.argv[2]+".json"),data)
