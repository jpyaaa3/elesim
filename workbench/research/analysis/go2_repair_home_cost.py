"""Timing on full paired R trajectories only. Exclude all truncated controls."""
from collections import defaultdict
import json
from pathlib import Path

import numpy as np


def intervals(z):
    case = json.loads(str(z["case"]))
    if str(z["fault"]) or not len(z["rows"]) == case["n"]+case["tail"]+1:
        raise ValueError("quality failures with shortened trajectories have no paired timing")
    ms, elapsed = z["ms"], z["elapsed_ms"]
    size = len(z["rows"])-1
    if ms.shape != (size,5) or elapsed.shape != (size,) or not np.isfinite(ms).all():
        raise ValueError("incomplete timing data")
    signal = ms[:, 0] + ms[:, 1] + ms[:, 4]
    recorded = elapsed + ms[:, 2:5].sum(1)
    if (not np.isfinite(recorded).all() or (ms < 0.).any()
            or (recorded < signal-1.e-6).any()):
        raise ValueError("bad timing clock")
    return np.column_stack((signal, recorded))


def longest(series):
    a = np.flatnonzero(np.diff(np.r_[False, series, False]))
    return int(np.diff(a)[::2].max()) if len(a) else 0


def stats(clips):
    data = np.concatenate(clips)
    return dict(ticks=len(data), p50_ms=np.median(data), p95_ms=np.quantile(data, .95),
                peak_ms=np.max(data), cumulative_s=data.sum()/1000, over_10=int((data>10.).sum()),
                longest_over_10=max(longest(clip>10.) for clip in clips))


def groups(n, size):
    # First active walking tick is after warmup. Cold process creation is
    # not measured here. Include the overlapping 1st tick in the startup row.
    return dict(first=slice(0,1), start=slice(0,min(n,96)), cruise=slice(96,n),
                release=slice(n,min(n+1,size)), brake=slice(n,size), whole=slice(0,size))


def compare(pairs, candidate_root):
    by_segment, sources = defaultdict(list), []
    for pair in pairs:
        if not pair["comparable"] or not pair["home_completed"] or not pair["candidate_completed"]:
            continue
        old = Path(pair["home_from"])/(pair["home_name"]+".npz")
        new = candidate_root/(pair["candidate_name"]+".npz")
        with np.load(old, allow_pickle=False) as a, np.load(new, allow_pickle=False) as b:
            ac, bc = (json.loads(str(z['case'])) for z in (a,b))
            if (ac["n"] != bc["n"] or ac['tail'] != bc['tail'] or
                    ac.get('film',True) != bc.get('film',True)):
                continue
            if any("elapsed_ms" not in z or "ms" not in z for z in (a,b)):
                continue
            clips = intervals(a), intervals(b)
            for side,z,clip in zip(("RHome","RFixed"), (a,b), clips, strict=True):
                sources.append(dict(pair=pair["pair"], group=pair["group"], side=side,
                                    setup_s=float(z["setup_seconds"]), wall_s=float(z["wall"]),
                                    ticks=len(clip), controller_total_s=clip[:, 0].sum()/1000,
                                    observed_total_s=clip[:, 1].sum()/1000))
                for phase, slot in groups(ac['n'],len(clip)).items():
                    if not len(clip[slot]):
                        continue
                    for i, scope in enumerate(("walk", "instrumented")):
                        by_segment[(pair["group"],side,phase,scope)].append(clip[slot,i])
    summary = [dict(group=g, side=s, phase=p, scope=scope, pairs=len(clips), **stats(clips))
               for (g,s,p,scope),clips in by_segment.items()]
    return summary, sources
