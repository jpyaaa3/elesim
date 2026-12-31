"""Independent RK2 constraint replay on a captured MPPI packet, not a gait trial."""
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.spatial import ConvexHull

from elesim_sim.robot.go2.pympc_jax import _MppiInputLayout, _support_extension_cost
from .go2_gen2_deadline_transfer_pairs import require


def advance(x, linear, torque, inertia, inverse):
    r,p = x[6:8]
    sr,cr,cp = np.sin(r), np.cos(r), max(np.cos(p),.05)
    w = x[9:12]
    yaw = (sr*w[1]+cr*w[2])/cp
    rate = [w[0]+np.sin(p)*yaw, cr*w[1]-sr*w[2], yaw]
    angular = inverse @ (Rotation.from_euler("xyz",x[6:9]).inv().apply(torque)-np.cross(w,inertia@w))
    return np.r_[x[3:6],linear,rate,angular]


def simulate(fields, force, meta):
    x,ref,feet,contacts,loads,mass,inertia,inverse,_,_,hips,geo,_,landing,maps,bias,limit = fields
    dt = meta["dt"]
    require(force.shape==(12,4,3) and np.isfinite(force).all(), "invalid horizon force")
    fz = force[:,:,2]
    require(fz.min()>=-1.e-5 and fz.max()<=meta["fz"]+1.e-5
            and (abs(force[:,:,:2])<=meta["friction"]*fz[:,:,None]+1.e-5).all()
            and not force[contacts==0].any(), "force bounds")
    states, cost, over = [], 0., []
    for i,f in enumerate(force):
        applied=f*loads[i,:,None]
        net=applied.sum(axis=0)
        linear=net/mass+[0.,0.,-9.81]
        torque=np.cross(feet[i]-x[:3],applied).sum(axis=0)
        mid=x+.5*dt*advance(x,linear,torque,inertia,inverse)
        x=x+dt*advance(mid,linear,torque-np.cross(mid[:3]-x[:3],net),inertia,inverse)
        states.append(x)
        err=x-ref
        err[6:9]=np.arctan2(np.sin(err[6:9]),np.cos(err[6:9]))
        nominal=mass*9.81/max(1., contacts[i]@loads[i])
        effort=((f-contacts[i,:,None]*[0.,0.,nominal])**2*[.001,.001,.0001]).sum()
        foot=Rotation.from_euler("xyz",x[6:9]).inv().apply(feet[i]-x[:3])
        extension=geo*_support_extension_cost(np,foot-hips,np.maximum(contacts[i]*loads[i],landing))
        cost+=dt*((err**2)@[0,0,200000,2000,2000,8000,8000,8000,0,200,200,2000]+effort+extension)
        diff=abs(np.einsum("ijk,ik->ij",maps[i],applied)+bias[i])-limit[i]
        over.append(np.max(np.where(contacts[i,:,None]>0,diff,-np.inf)))
    states=np.array(states)
    tilt=np.max(abs(states[:,6:8]),axis=1)
    bad=np.flatnonzero(tilt>1.2)
    valid=not bad.size and max(over)<=.0001 and np.isfinite(cost)
    return dict(peak_deg=np.rad2deg(tilt.max()), first_tilt_ms=round(1000*dt*(1+int(bad[0]))) if bad.size else None,
                torque_excess_nm=max(0.,max(over)), terminal_z_mm=1000*states[-1,2],
                terminal_vy=states[-1,4], cost=float(cost) if valid else None)


def diagnose(z,meta):
    fields = _MppiInputLayout(12).unpack(z["probe_packet"].astype(float))
    x,_,feet,contacts,loads=fields[:5]
    report={}
    for k in ("xla4","xla8"):
        report[k]=simulate(fields,z["probe_"+k+"_horizon"].astype(float),meta)
    if np.all(contacts==1.) and np.all(loads==1.):
        planes=ConvexHull(feet[0,:,:2]).equations
        edge=planes[np.argmax(planes[:,:2]@x[:2]+planes[:,2])]
        report.update(outside_edge_mm=1000*(edge[:2]@x[:2]+edge[2]),outward_m_s=edge[:2]@x[3:5])
        floor=np.zeros_like(feet)
        floor[:,:,2]=fields[12]
        report["floor_only"]=simulate(fields,floor,meta)
    return report


def placement(z):
    """Outward distance to the hull of all four foot positions, including swing."""
    n = len(z["rows"])
    require(np.array_equal(z["held_ticks"][180:],np.arange(n)), "pose clock mismatch")
    poses=z["held_samples"][180:].astype(float)
    m=z["g2_mass"].astype(float)
    count=len(m)
    pos=poses[:,14:14+3*count].reshape(n,count,3)
    quat=poses[:,14+3*count:].reshape(-1,4)
    require(np.allclose(np.linalg.norm(quat,axis=1),1.,atol=1.e-5), "invalid link quaternion")
    local=np.tile(z["held_centers"],(n,1))
    center=pos+Rotation.from_quat(quat[:,[1,2,3,0]]).apply(local).reshape(n,count,3)
    com=np.average(center,axis=1,weights=m)
    feet=z["rows"][:,44:56].reshape(n,4,3)
    margin=[]
    for point,foot in zip(com,feet):
        eq=ConvexHull(foot[:,:2]).equations
        margin.append(1000*float(max(eq[:,:2]@point[:2]+eq[:,2])))
    return np.asarray(margin)
