"""Reproduce the two archived reversal panels and probe isolated early authority."""
from copy import deepcopy
import numpy as np

if __package__:
    from . import go2_gen2_lateral_reversal as original
else:
    import go2_gen2_lateral_reversal as original


WEIGHTS = original.WEIGHTS
BATCHES = original.BATCHES
ARMS = ("parent", "zero", "plus", "minus")


def variant(case, arm):
    row = deepcopy(case)
    row["name"] = arm+"-"+row["name"]
    spec = row["robust"]
    if arm != "parent":
        with np.load(spec["path"], allow_pickle=False) as z:
            spec.update(deadline="steer-translate-v1", anchor=z["actor"][2].tolist())
        if arm != "zero":
            spec.update(probe_early=True, sigma=.12, noise=2261971 + case["seed"],
                        sign=1 if arm == "plus" else -1)
    return row


def expand(public, weights, *, batch):
    return [variant(c, arm) for c in original.expand(public, weights, batch=batch)
            for arm in ARMS]


def _strip(case):
    arm, name = case["name"].split("-", 1)
    spec = {k: case["robust"][k] for k in ("path", "sha256", "mode")}
    plain = dict(case, name=name, robust=spec)
    original.check_role(plain, case["gen2_screen"])
    if arm not in ARMS or variant(plain, arm) != case:
        raise ValueError("unregistered probe")
    return plain


def check_role(case, label):
    return original.check_role(_strip(case), label)


def check_panel(trials, *, batch=None):
    rows = [_strip(c) for c in trials]
    if any(variant(r, arm) != c for r, c, arm in zip(rows, trials, ARMS*4, strict=True)):
        raise ValueError("unordered probe")
    if any(x != rows[(i//4)*4] for i, x in enumerate(rows)):
        raise ValueError("mismatched signed rows")
    original.check_panel(rows[::4], batch=batch)
