"""Verify a protected Stand interruption on the public v10 brake screen."""
from hashlib import sha256
from io import BytesIO

import numpy as np

from . import go2_gen2_landing_replay as landing
from .go2_compound_score import commanded, history, solver_audit
from .go2_gen2_terminal import replay_trace
from .go2_robust_acceptance_registry import parse, require
from .go2_robust_acceptance_trials import audit_targets


def _protected(z, ref, profile):
    case = parse(str(z["case"]))
    proof = case.get("gen2_brake_roles", {})
    role = case.get("gen2_screen", "")
    batch = proof.get("batch")
    index = proof.get("index")
    labels = {"dr": ("dr",), "off_prev": ("off", "prev")}
    require(type(index) is int and index in (0, 1) and case.get("split") == ("A", "open")[index]
            and case.get("path") == "D2"
            and case.get("gen2_stage_two") is True and case.get("stratum") == "load_arm"
            and case.get("gen2_terminal") == "angular135" and case.get("tail") == 300
            and case.get("boot") is True and "train_block" not in case and "gen2_dispatch" not in z
            and proof.get("analysis_only") is True and proof.get("promote") is False
            and role in {k+s for k in labels.get(batch, ()) for s in ("226101", "226102")}
            and case.get("ablate") == ("off" if role.startswith("off") else None),
            "unregistered brake protection")
    data = landing.inputs(z, profile=profile)
    w, r, phases = data["write"], data["rows"], data["stages"]
    n, release = len(w), case["n"]
    history(z, case, r, w, z["ms"], "unloaded_stand")
    require(n >= release+26 and phases.shape == (n+1,) and phases[-1] == "zero"
            and np.array_equal(r[:, 56:], commanded(case, n)) and all(solver_audit(z, case, w))
            and np.isin(w[:, 1], [0, 1]).all() and data["trace"].shape == (n, 39)
            and np.isfinite(data["trace"]).all(), "invalid brake timeline")
    held = np.flatnonzero(phases[:-1] == "hold")
    pos = np.flatnonzero(w[:, 1])
    require(len(held) >= 2 and len(pos) >= 2 and release+24 <= pos[0] <= held[0]
            and np.array_equal(held, np.arange(held[0], n))
            and np.array_equal(pos, np.arange(pos[0], n))
            and np.array_equal(z["robust_phase"] == "hold", phases[:-1] == "hold"),
            "missing contiguous hold")
    loads = r[held, 10:14]
    require((loads >= 0).all() and (loads[:-1] > 5.).all() and loads[-1].min() <= 5.
            and np.array_equal(z["robust_feedback"][held, 12:16], loads),
            "unverified first hold loss")
    # The faulting write skips trim and damping. The actor still writes its
    # bounded residual on the untrimmed Stand target, including an odd tick.
    audit_targets(z, case, "off" if role.startswith("off") else "candidate")
    targets = data["robust_targets"]
    require(np.array_equal(targets[-1, 26:38], data["stand"].reshape(12))
            and np.allclose(targets[-1, 38:], w[-1, 7:], atol=2.e-8, rtol=0),
            "incorrect final Stand write")
    # Preserve every damping record. Both replays must explain exactly the
    # position writes preceding the trigger, with no padding or dropped trace.
    for key in ("write", "robust_targets", "rows", "trace", "stages"):
        data[key] = data[key][:-1]
    result = landing.check(data, ref, bound308=True)
    return dict(result, status="FAIL", fault="unloaded_stand", complete=False,
                promote=False, analysis_only=True, ticks=len(data["terminal_trace"]),
                damping=replay_trace(data, ref), physical_ticks=n,
                hold_loss=dict(hold_tick=int(held[0]), trigger_tick=n-1, loads_n=loads[-1].tolist()))


def audit_file(path, digest, ref, *, profile=None):
    """Use the ordinary replay except for a verified final hold protection."""
    raw = path.read_bytes()
    require(sha256(raw).hexdigest() == digest, "changed record " + path.name)
    with np.load(BytesIO(raw), allow_pickle=False) as z:
        if str(z["fault"]) == "unloaded_stand":
            return dict(_protected(z, ref, profile), sha256=digest)
    return landing.audit_file(path, digest, ref, profile=profile)
