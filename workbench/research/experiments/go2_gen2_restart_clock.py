"""Registered full-Stand restart diagnostic. No shortened braking or fallback."""
import numpy as np


def restart_clock(c):
    events=c.get("switch",[])
    if (c.get("gen2_restart")!="stand" or c.get("gen2_terminal")!="angular135"
            or c.get("path")!="D2" or not c.get("event_stop") or len(events)!=2
            or any(k in c for k in ("train_block","gen2_route","correction","gen2_landing","switch_policy"))
            or c.get("ablate") not in (None,"off")):
        raise ValueError("unregistered full-stop restart")
    (stop,neutral),(start,direction)=events
    if (type(stop) is not int or type(start) is not int or stop<150 or start-stop!=220
            or start%2 or c["n"]-start<150 or np.shape(neutral)!=(3,) or np.any(neutral)
            or np.shape(direction)!=(3,) or not np.isfinite(direction).all() or not np.any(direction)):
        raise ValueError("invalid Stand interval")
    return stop,start,c["n"]


def next_stop(terminal, variant):
    """Retain the trace but leave velocity history in the first landing."""
    fresh=type(terminal)(variant)
    fresh.trace=terminal.trace
    return fresh
