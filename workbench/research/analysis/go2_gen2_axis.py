"""Recompute stage-one arm delivery on the same physical clock as locomotion."""
import numpy as np
from .go2_gen2_pair import require
from ..experiments.go2_compound_domains import TRACKING
from ..experiments.go2_gen2_physics import trajectory


def delivery(case,z):
    p=case["gen2_probe"]
    q=trajectory(case)
    axis=p["axis"]
    half=p["half_ticks"]
    require(type(axis) is int and axis in range(4)
            and np.flatnonzero(np.ptp(q,axis=0)).tolist()==[axis]
            and np.array_equal(q,q[::-1]),"single axis round trip")
    width=float(abs(q[half,axis]-q[0,axis]))
    fraction=float(np.max(abs(np.diff(q[:,axis])))*100/p["speed_limit"])
    acceleration=float(10/np.sqrt(3)*width/(half*.01)**2)
    bound=(.035,np.deg2rad(15),np.deg2rad(30)/5,np.deg2rad(30)/5)[axis]
    require((.01 if axis==0 else 0)<=width<=bound and .20<=fraction<=.35
            and acceleration<=p["accel_limit"] and np.isclose(width,np.ptp(q[:,axis])),
            "axis envelope")
    actual,n,tracked,ratio = _readback(q,z)
    repeats=[1,1,5,5]
    measured=(actual[:,0],actual[:,1],actual[:,2:7].sum(1),actual[:,7:].sum(1))[axis]
    reference=q[:,axis]*repeats[axis]
    tol=.002 if axis==0 else np.deg2rad(2)
    result=dict(axis=axis,measured_ticks=n,speed_fraction=fraction,commanded_span=width*repeats[axis],
                complete=n>=len(q),max_tracking_ratio=ratio,tracked=tracked,reached=False)
    if n>=len(q):
        points=[0,half,2*half]
        err=float(np.max(abs(measured[points]-reference[points])))
        signed=float(measured[half]-measured[0])
        result.update(measured_signed=signed,endpoint_error=err,
                      reached=bool(tracked and err<=tol and abs(signed-(reference[half]-reference[0]))<=tol))
    return result



def _readback(q,z):
    actual=z["arm_measured"]
    n=len(actual)
    target=q[np.minimum(np.arange(n),len(q)-1)]
    require(actual.shape==(len(z["rows"])-1,12) and np.isfinite(actual).all()
            and np.array_equal(z["arm_target"],target),"missing arm sample or wrong target")
    repeats=[1,1,5,5]
    error=np.abs(actual-np.repeat(target,repeats,axis=1))
    ratio=float(np.max(error/np.repeat(TRACKING,repeats),initial=0.))
    tracked=bool(n and ratio<=1 and not len(z["domain_contacts"]))
    require(tracked==bool(z["arm_tracking_ok"]) and np.isclose(ratio,float(z["arm_max_ratio"])),
            "inconsistent tracking report")
    return actual,n,tracked,ratio


def paired_delivery(case,z):
    """Check both axes at the commanded times, including signed return and peak rate."""
    from ..support.go2_gen2_second_screen import envelope
    p=case["gen2_probe"]
    q=trajectory(case)
    limits=np.array(p["speed_limits"])
    expected=envelope(q,limits,np.array(p["accel_limits"]))
    axes=expected["axes"]
    require(len(axes)==2 and axes==p["axes"] and
            np.allclose(expected["speed_fraction"],p["speed_fraction"]),"wrong paired sweep")
    actual,n,tracked,ratio=_readback(q,z)
    half=len(q)//2
    measured=np.column_stack((actual[:,:2],actual[:,2:7].sum(1),actual[:,7:].sum(1)))
    command=q*[1,1,5,5]
    result=dict(measured_ticks=n,complete=n>=len(q),tracked=tracked,max_tracking_ratio=ratio,
                reached=False,axes={})
    if n<len(q):
        return result
    points=[0,half,2*half]
    for axis,frac in zip(axes,expected["speed_fraction"],strict=True):
        unit=1000. if axis==0 else 180/np.pi
        sent=command[:,axis]*unit
        seen=measured[:len(q),axis]*unit
        error=float(np.max(abs(seen[points]-sent[points])))
        stroke=float(np.max(abs(np.diff(seen[points])-np.diff(sent[points]))))
        result["axes"][str(axis)]=dict(unit="mm" if axis==0 else "deg",
            sent=float(sent[half]-sent[0]),measured=float(seen[half]-seen[0]),
            commanded_peak_per_s=float(np.max(abs(np.diff(sent)))*100),
            measured_peak_per_s=float(np.max(abs(np.diff(seen)))*100),
            speed_fraction=frac,endpoint_error=error,stroke_error=stroke,
            reached=bool(error<=2. and stroke<=2.))
    result["reached"]=bool(tracked and all(a["reached"] for a in result["axes"].values()))
    return result
