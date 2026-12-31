"""Public four-axis D2 probes with a mass fixed to the claw midpoint.

Only the registered tickwise path is used. This diagnostic confers no
certification for a direct Pilot jump or for a cylinder held by the arm.
"""
from hashlib import sha256
import json

import numpy as np

if __package__:
    from .go2_compound_domains import HOME
    from .go2_gen2_physics import trajectory
else:
    from go2_compound_domains import HOME
    from go2_gen2_physics import trajectory


SPEED = (.149766, 2.6139098075418277, .2877698870688251, .2877698870688251)
ACCEL = (.1072885, 1.8725375745259363, .4494090178862247, .4494090178862247)
MASSES = (.25, .5)
# D2 input digests, including Pilot and Sim geometry results, mass,
# surface, trajectory, controller parameters and all scene labels.
_REGISTERED = {
    "grip4-0-WQ": "60b69270b9f37f02de68f8533b649e3387af81c727f9e5b332cad74c79d15755",
    "grip4-0-WE": "7999d4d22be5d6b9e845331658bf85b84d0ffa6a6b88cd4bddd070c5eac30696",
    "grip4-0-SQ": "5fdf3b1996fd238890e6384362086cd171a32abad4fe9daf8c5c952468fb89a5",
    "grip4-0-SE": "7210a62eb333023b8b6be565e7068f34d3de94aa044000901573224c2a72ef7b",
    "grip4-0-AQ": "28966ef3fbbdae44854146cd97fcb58fc050506ec6e0c472589ad4f8fdac4ba2",
    "grip4-0-AE": "423e11f3ae0e931fa4a2508297e9848c617d6b4282fd239c537e8d0c76636b6e",
    "grip4-0-DQ": "d675302e2cae5b0d4649d45136fd23a42f3ab5848028e689d939fdaa60dfc104",
    "grip4-0-DE": "23e89a9b5586f62bc2e4914d87e083eac7e1462574d6a68637d24d58628c617a",
    "grip4-1-WQ": "d1de02531f488acc8473866ebd8c6ab2128c619d702fe0f6e27071dbd7d29297",
    "grip4-1-WE": "e34e5e30536f5abeea459b8975a454e2635a9224d0fe6bdeef9837aeae660354",
    "grip4-1-SQ": "56474c763b38e59f8f4b1c7cc393bbd898fbb6834836758ecc083d2452cfb64e",
    "grip4-1-SE": "dfeee2889dd889d4d2f1ba6d8729ccc606e4214c59321e706f74c25c78d236c3",
    "grip4-1-AQ": "8c42b189ccdbe3eedded7b67cae44bfd8aa006f07fb0ec95fa3a113692bc56d9",
    "grip4-1-AE": "70f2ec89669847ea83b3959f24523a8a6f488e73e222080d2aca7b0c8fd1e32e",
    "grip4-1-DQ": "e938e3d31cc3e7f060637949bc55eb009f20b4ca5d908f22ac1dabb70024ad28",
    "grip4-1-DE": "bb3ca8a574887b50ad8295bb810c75b6d4201ccb1655c14b561b0f89758b95d1",
}


def digest(case):
    # Pilot's unused direct jump can time out before reporting the colliding
    # pair. Retain its full text in the frozen plan, bind the rejection and
    # segment here, and bind every field of the executed tickwise checks.
    probe = case["gen2_probe"]
    direct = dict(probe["pilot_direct"])
    if direct.get("accepted") is not False or not isinstance(direct.pop("reason", None), str):
        raise ValueError("unexpected direct movement result")
    data = dict(case, gen2_probe=dict(probe, pilot_direct=direct))
    return sha256(json.dumps(data, sort_keys=True, allow_nan=False).encode()).hexdigest()


def envelope(q):
    """Stage-three limits for a quintic out-and-back through Home."""
    h = len(q)//2
    if (h < 1 or q.shape != (2*h+1, 4) or not np.isfinite(q).all()
            or not np.array_equal(q[0], HOME) or not np.array_equal(q, q[::-1])):
        raise ValueError("invalid four-axis sweep")
    span = np.ptp(q, axis=0)
    duration = h * .01
    peak = span * (10/np.sqrt(3)) / duration**2
    fraction = 1.875*span/duration/SPEED
    samples = np.vstack([q[0], q, q[-1]])
    v = np.diff(samples, axis=0)*100.
    sampled = abs(v).max(axis=0)/SPEED
    if (not .02 <= span[0] <= .1 or np.any(abs(q[:, 1:]) > np.deg2rad([90., 36., 36.]))
            or np.any((q[:, 0] < -.13) | (q[:, 0] > 0.))
            or np.any(span[1:] > np.deg2rad([90., 24., 24.]))
            or np.any(sampled < .2) or np.any(fraction > .65) or np.any(sampled > .65)
            or np.any(peak > ACCEL) or np.any(abs(np.diff(v, axis=0))*100. > ACCEL)):
        raise ValueError("four-axis travel or rate limit")
    return dict(half_ticks=h, axes=[0, 1, 2, 3], speed_fraction=sampled.tolist(),
                peak_accel=peak.tolist(), speed_limits=list(SPEED), accel_limits=list(ACCEL))


def full_path(q, release):
    if type(release) is not int or not len(q) <= release <= 600:
        raise ValueError("sweep overlaps stopping or stand")
    path = np.tile(np.asarray(HOME, dtype="<f8"), (180+release+300+1, 1))
    path[181:181+len(q)] = q
    return path


def brake_overlap(parent):
    """Register a public D2 comparison with maximum return speed at release.

    Move the Home dwell only. Bind the original registration and the new
    physical clock separately. This is never a field or training request.
    """
    if "gen2_brake_sweep" in parent:
        raise ValueError("duplicate sweep shift")
    original = checked_path(parent)
    half = parent["gen2_probe"]["half_ticks"]
    n = parent["n"]
    if half != 210 or parent["tail"] != 300 or parent.get("settle", 180) != 180:
        raise ValueError("unexpected paired sweep clock")
    start = n - 3*half//2
    last = start + 2*half
    if start < 0 or last >= n+200:
        raise ValueError("motion outside brake comparison")
    full = np.tile(original[0], (len(original), 1))
    full[181+start:181+last+1] = original[181:181+2*half+1]
    stamp = dict(start=start, last=last, release=n, source_scene=parent.get("scene"),
                 source_sha256=sha256(original.tobytes()).hexdigest(),
                 path_sha256=sha256(full.tobytes()).hexdigest())
    return stamp, full


def checked_path(case):
    # The independent trial worker adds boot=True to a frozen plan row.
    spec = dict(case)
    if "gen2_brake_sweep" in spec:
        supplied = spec.pop("gen2_brake_sweep")
        if not isinstance(supplied, dict):
            raise ValueError("missing paired sweep stamp")
        if "scene" in spec:
            spec["scene"] = supplied.get("source_scene")
        expected, full = brake_overlap(spec)
        if json.dumps(supplied, sort_keys=True) != json.dumps(expected, sort_keys=True):
            raise ValueError("unregistered sweep timing")
        return full
    if spec.pop("boot", True) is not True or digest(spec) != _REGISTERED.get(spec["name"]):
        raise ValueError("unregistered public gripper sweep")
    plant = case["gen2_carry"]
    report = plant["expected"]
    probe = case["gen2_probe"]
    q = trajectory(case)
    path = full_path(q, case["n"])
    limits = envelope(q)
    if (report["mode"] != "G" or report["payload"]["mass_kg"] not in MASSES
            or not np.array_equal(plant["static_pose"], HOME)
            or case["path"] != "D2" or case["split"] != "grip_sweep"
            or case["analysis_only"] is not True or case["promote"] is not False
            or any(k in case for k in ("train_block", "robust", "gen2_screen", "gen2_surface_roles"))
            or probe["axes"] != limits["axes"] or probe["half_ticks"] != limits["half_ticks"]
            or any(not np.allclose(probe[k], limits[k], rtol=0., atol=1.e-12)
                   for k in ("peak_accel", "speed_fraction", "speed_limits", "accel_limits"))
            or not probe["legacy_segment"]["minimum_margin_m"] > 0
            or plant["certificate"]["path_sha256"] != sha256(path.tobytes()).hexdigest()):
        raise ValueError("invalid gripper-only diagnostic")
    return path
