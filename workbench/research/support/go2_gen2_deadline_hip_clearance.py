"""Public upper-load comparison of a bilateral hip travel damper."""
from pathlib import Path
import numpy as np


def damp(q, previous):
    # Both hips use outward-positive coordinates. Extrapolate the measured
    # motion for three 10 ms ticks and apply at most 1.2 Nm before clipping.
    outward = q * np.array([1., -1.])
    speed = np.clip(outward - previous, 0., .03)
    delta = np.clip(2. * (outward + 3. * speed - .44), 0., .06)
    delta[outward < .38] = 0.
    return outward, delta * np.array([-1., 1.])


def patch_servo(files):
    out = dict(files)
    out[Path(__file__).name] = Path(__file__).read_bytes()
    key = "go2_compound_trial.py"
    text = files[key].decode()
    for old, new in (
        ("    rows, states, writes, costs, links, quats = [], [], [], [], [], []", """    rows, states, writes, costs, links, quats = [], [], [], [], [], []
    from go2_gen2_deadline_hip_clearance import damp
    hip_log=[]
    hip_previous=np.ones(2)"""),
        ("                    if np.any(robust.delta):", """                    hip_delta=np.zeros(2)
                    if age < 0:
                        if hip_log and k != hip_log[-1][0]+1:
                            hip_previous=np.ones(2)
                        hip_q=sensed.q[0,:2]
                        hip_previous,hip_delta=damp(hip_q,hip_previous)
                        hip_log.append(np.r_[k,hip_q,hip_delta])
                    if np.any(hip_delta):
                        goal=goal.copy()
                        goal[:2]+=hip_delta
                    if np.any(robust.delta) or np.any(hip_delta):"""),
        ("write=writes,", "write=writes,hip_log=hip_log,"),
    ):
        if text.count(old) != 1:
            raise ValueError("changed servo path")
        text = text.replace(old, new)
    compile(text, key, "exec")
    out[key] = text.encode()
    return out


def overlay(files, rows, registered):
    from . import go2_gen2_deadline_upper as upper
    return patch_servo(upper.overlay(files, rows, registered))


def worker_sources(template, pins, rows, registered):
    from . import go2_gen2_deadline_upper as upper
    return patch_servo(upper.worker_sources(template, pins, rows, registered))


def check_trace(log, feedback, phases):
    if (log.ndim != 2 or log.shape[1] != 5 or not len(log)
            or not np.isfinite(log).all() or not np.array_equal(log[:, 0], np.flatnonzero(phases == "walk"))
            or log[0, 0] < 0 or log[-1, 0] >= len(feedback)
            or np.any(log[:, 0] % 1)):
        raise ValueError("invalid hip timing")
    measured = feedback[log[:, 0].astype(int), 16:18]
    if not np.allclose(log[:, 1:3], measured, atol=1.e-6, rtol=0):
        raise ValueError("hip feedback mismatch")
    previous = np.ones(2)
    last = -1
    for row in log:
        if row[0] != last + 1:
            previous = np.ones(2)
        last = row[0]
        previous, delta = damp(row[1:3], previous)
        if not np.allclose(delta, row[3:], rtol=0, atol=1.e-7):
            raise ValueError("hip adjustment mismatch")


def score(case, z, registered, stand=None):
    from . import go2_gen2_deadline_upper as upper
    check_trace(z["hip_log"], z["robust_feedback"], z["robust_phase"])
    from ..analysis.go2_gen2_deadline_hip_audit import final_servo
    return upper.score(case, final_servo(z), registered, stand)
