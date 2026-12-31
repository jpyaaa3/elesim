"""Stage-two held-cylinder rail travel. Geometry only, no walking verdict."""
from hashlib import sha256
from xml.etree import ElementTree as ET

import numpy as np

from .go2_gen2_arm import diagnose
from .go2_gen2_hug import MODEL, geometry, static_certificate


def rail_path(pose, span_mm, half_ticks, *, settle=180, release=420, tail=300):
    """Out-and-back quintic. The entry pose already holds the registered object."""
    if (type(half_ticks) is not int or half_ticks < 1 or not 15 <= span_mm <= 65
            or settle < 0 or 2*half_ticks > release or tail != 300):
        raise ValueError("rail range or timing")
    # Evaluate the quintic numerator with integers. Vector pow differs by
    # a few ulps across NumPy builds and changes the path certificate.
    h = half_ticks
    travel = np.array([float(span_mm)*i**3*(10*h*h-15*i*h+6*i*i)/(1000*h**5)
                       for i in range(h+1)])
    path = np.tile(np.asarray(pose, dtype="<f8"), (settle+release+tail+1, 1))
    path[settle+1:settle+2*half_ticks+2,0] -= np.r_[travel,travel[-2::-1]]
    return path


def rail_certificate(span_mm, half_ticks, *, index=42, settle=180, release=420):
    from ..support.go2_gen2_development import settings
    speed, accel = settings()
    duration = half_ticks*.01
    if duration <= 0:
        raise ValueError("rail time")
    fraction = 1.875*span_mm*.001/(duration*speed[0])
    peak_accel = 10/np.sqrt(3)*span_mm*.001/duration**2
    if not (.2 <= fraction <= .5 and peak_accel <= accel[0]):
        raise ValueError("rail speed or acceleration")
    rest, anchor = static_certificate(index=index, ticks=3)
    q = rail_path(rest[0],span_mm,half_ticks,settle=settle,release=release)
    rail = ET.parse(MODEL).find("./joint[@name='j_plate_housing']")
    bounds = rail.find("limit")
    if (rail.get("type")!="prismatic" or rail.find("axis").get("xyz")!="1 0 0"
            or q[:,0].min()<float(bounds.get("lower")) or q[:,0].max()>float(bounds.get("upper"))):
        raise ValueError("unsupported rail geometry")
    sweep = q[settle+1:settle+2*half_ticks+2]
    info = diagnose(half_ticks, paths_in={"loaded":sweep})
    checks = info["paths"]["loaded"]
    if not all(checks[k]["accepted"] for k in ("pilot_direct","pilot_tickwise","sim_samples","legacy_segment")):
        raise ValueError("loaded path denied")
    # Contacts, camera, wedge, jaws and housing move rigidly with the cylinder.
    # For fixed obstacles, distance can shrink by at most the full stroke,
    # including between sampled poses. Limb motion is checked on the actual run.
    ref = geometry(index)
    moving = {name for name in ref["gaps"] if name!="plate"}
    if not set(anchor["contact_links"]).issubset(moving):
        raise ValueError("contact outside rail subtree")
    far = geometry(index,linear_mm=ref["linear_mm"]-span_mm)
    if not np.allclose(np.subtract(ref["center"],far["center"]),[span_mm,0,0],rtol=0,atol=1e-8):
        raise ValueError("non-rigid payload translation")
    margin = min(min(ref["body"].values())-span_mm-20.,
                 ref["gaps"]["plate"][0]-span_mm, min(checks["body_floor_min_mm"])-20.,
                 1000*checks["legacy_segment"]["minimum_margin_m"],min(anchor["clearance_margin_mm"]))
    if not margin > 0:
        raise ValueError("insufficient continuous clearance")
    return q, dict(anchor, scope="rail only, nominal legs, actual trajectory requires separate audit",
                   path_sha256=sha256(q.tobytes()).hexdigest(), path_samples=len(q),
                   clearance_margin_mm=[float(margin)]*len(q),
                   contact_errors_mm=[anchor["contact_errors_mm"][0]]*len(q),
                   rail=dict(half_ticks=half_ticks,span_mm=span_mm,release=release,settle=settle,
                             speed_fraction=float(fraction),peak_accel=float(peak_accel),
                             sweep_sha256=checks["target_sha256"], checks=checks))
