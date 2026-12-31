"""Physical step k affects measured row k+1. Never infer a push from tilt."""
import numpy as np
from .go2_robust_acceptance_registry import require


def impact(case, z, ticks):
    if "gen2_impacts" in case or "g2_impact_pose" in z:
        from .go2_gen2_impact_readback import verify_trace
        require("gen2_impacts" in case and "g2_impact_pose" in z and not case.get("push")
                and not any(e["type"] == "push" for e in case.get("events", ())),
                "unregistered or overlapping force sources")
        horizon = case.get("n", 350)+case.get("tail", 300) if str(z.get("fault", "")) else ticks
        reports = verify_trace(case["gen2_impacts"], z, ticks, planned_ticks=horizon)
        if not reports:
            return None
        intervals = tuple((r["start"], r["recovery_end"]) for r in reports)
        return intervals[0] if len(intervals) == 1 else intervals
    force = z.get("domain_force", np.empty((0, 4)))
    if any(e["type"] == "push" for e in case.get("events", ())):
        from .go2_robust_domain import _force
        info, issues = _force(z, case, z["rows"])
        require(not issues and info["force_tick"] + 60 <= ticks, "unverified impulse")
        return info["force_tick"], info["force_tick"] + 60
    if not case.get("push"):
        require(not force.size, "unregistered push")
        return None
    # The current compound domain applies a single 100..109 pulse.
    require(force.shape == (10, 4) and np.isfinite(force).all()
            and np.array_equal(force[:, 0], np.arange(100, 110))
            and (np.linalg.norm(force[:, 1:], axis=1) > 0).all()
            and ticks >= 160, "missing or mismatched push history")
    return 100, 160


def intervals(pulse):
    """Retain the original two-number encoding for single-impact records."""
    if pulse is None:
        return ()
    require(isinstance(pulse, (list, tuple)) and len(pulse) > 0, "empty pulse record")
    pairs = pulse if isinstance(pulse[0], (list, tuple)) else (pulse,)
    previous = 0
    for start, end in pairs:
        require(type(start) is int and type(end) is int and previous <= start < end,
                "invalid or overlapping recovery windows")
        previous = end
    return tuple(map(tuple, pairs))


def tracking_windows(windows, u, pulse):
    if pulse is None:
        return windows
    spans = intervals(pulse)
    result = []
    for a, b in windows:
        cursor = a
        pieces = []
        for start, end in spans:
            if cursor >= b or start >= b:
                break
            if min(start, b)-cursor >= 50:
                pieces.append((cursor, min(start, b)))
            cursor = max(cursor, end)
        if b-cursor >= 50:
            pieces.append((cursor, b))
        require(pieces, "register a sustained tracking window outside impact")
        result.extend(pieces)
    for i, (_, end) in enumerate(spans):
        if end >= len(u) or not u[end].any():
            continue
        post = u[end:end+50]
        if len(post) == 50 and (post == post[0]).all():
            require(i+1 == len(spans) or end+50 <= spans[i+1][0],
                    "another pulse masks the post-impact command")
            result.append((end, end+50))
        else:
            require(any(a >= end and u[a].any() for a, _ in result)
                    or not u[end+len(post):].any(), "missing post-impact command")
    return sorted(set(result))
