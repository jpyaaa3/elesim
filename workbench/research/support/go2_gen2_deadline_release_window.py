"""Public paired probes of CTS release timing. No change to the landing servo."""
from pathlib import Path

import numpy as np


def release_window(mode, brake, sample, last):
    if last[0] <= 0 or last[1] or not last[2] or getattr(brake, "swing_window", 0) != 6:
        return None
    yaw = sample.rpy[0, 2]
    axis = np.array([np.cos(yaw), np.sin(yaw)])
    reach = (sample.feet[0, :2, :2] - sample.pos[0, :2]) @ axis
    loads = sample.loads[0]
    if mode == "departure":
        # bound_launch cancelled an otherwise eligible departure. Preserve
        # the original unload confirmation only for a short trailing toe.
        if (getattr(brake, "brake_lead", 0) != 1 or loads.min() <= 5.
                or loads[2:].min() < .10 * loads.sum() or reach.min() >= .5 * .193):
            return None
        return int(reach.argmin())
    if mode == "arrival":
        pair = getattr(brake, "turn_pair", None)
        if pair is not None and loads[pair[0] ^ 1] <= 5.:
            return pair[0] ^ 1
        return None
    raise ValueError("unknown release study")


def adjust(mode, brake, sample, leg, age, last, nominal):
    if leg is None or not 0 <= age < 24:
        return nominal
    if mode == "arrival":
        if age == 6 and brake.soft_taper:
            yaw = sample.rpy[0, 2]
            reach = (sample.feet[0, leg, :2]-sample.pos[0, :2]) @ [np.cos(yaw), np.sin(yaw)]
            if reach >= brake.ref["feet"][leg, 0]:
                brake.soft_taper = False
        return last * brake.ramp_factor(age)
    # Preserve the original brake_lead flag for the subsequent catch.
    if age == 0:
        brake.departing = [leg, 3-leg]
        brake.launch_limit = brake.swing_window
        brake.observe_release(age, sample)
    offset = brake.release_offset
    duration = 24 - offset
    progress = np.clip((age-offset)/duration, 0., 1.)
    return last * (1.-progress)**max(1., brake.power*duration/24.)


def check_namespace(text, reserved=None):
    import ast
    reserved = reserved or {"cts_release_probe", "release_mode", "release_trace", "release_leg", "release_prior"}
    for node in ast.walk(ast.parse(text)):
        if isinstance(node, ast.Name):
            name = node.id
        elif isinstance(node, ast.arg):
            name = node.arg
        elif isinstance(node, ast.alias):
            name = node.asname or node.name.split(".")[0]
        else:
            continue
        if name in reserved:
            raise ValueError("release probe name conflict: " + name)


def overlay(expected, entries, config):
    from . import go2_gen2_deadline_contact_probe as probe
    mode, donors = config
    if mode not in ("departure", "arrival"):
        raise ValueError("unregistered release study")
    probe.overlay(expected, entries, donors)
    files = expected.copy()
    files[Path(__file__).name] = Path(__file__).read_bytes()
    key = "go2_compound_trial.py"
    text = files[key].decode()
    check_namespace(text)
    for anchor, new in (
        ("    roll_log=[]", f"""    roll_log=[]
    import go2_gen2_deadline_release_window as cts_release_probe
    release_mode = {mode!r}
    release_trace = []
    release_leg = None"""),
        ("            if restart_mode:\n                dispatch.append", """            if age == 0:
                release_leg = cts_release_probe.release_window(release_mode,finish,sensed,last) if entry is None else None
            if release_leg is not None and entry is None and 0 <= age < 24:
                release_prior = actual.copy()
                actual = cts_release_probe.adjust(release_mode,finish,sensed,release_leg,age,last,actual)
                release_trace.append(np.r_[k,age,release_leg,release_prior,actual])
            if restart_mode:
                dispatch.append"""),
        ("    if replay:\n        evidence.update(replay.finish())", """    evidence["release_trace"] = np.asarray(release_trace).reshape(-1,9)
    if replay:
        evidence.update(replay.finish())"""),
    ):
        if text.count(anchor) != 1:
            raise ValueError("changed release path")
        text = text.replace(anchor, new)
    compile(text, key, "exec")
    files[key] = text.encode()
    return files


def worker_sources(template, pins, rows, config):
    from . import go2_gen2_deadline_training_protected as registry
    return overlay(registry._frozen_sources(template, pins), rows, config)


def score(case, z, config, stand):
    from . import go2_gen2_deadline_contact_probe as probe
    trace = z["release_trace"]
    if (trace.ndim != 2 or trace.shape[1] != 9 or not np.isfinite(trace).all()
            or not np.isin(trace[:, 2], [0, 1]).all() or not np.isin(trace[:, 1], np.arange(24)).all()):
        raise ValueError("invalid CTS release")
    return probe.score(case, z, config[1], stand)
