"""Locate where the original public overlay and the training overlay diverged."""
from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np

from .go2_robust_acceptance_registry import require, fingerprint, read
from .go2_robust_straight import first
from ..experiments.go2_robust_routes import fixed_support


def divergence(a, b):
    size = min(len(a), len(b))
    require(a.shape[1:] == b.shape[1:] and size > 0, "incompatible traces")
    changed = first((a[:size] != b[:size]).reshape(size, -1).any(axis=1))
    return size if changed is None and len(a) != len(b) else changed


def compare(a, b):
    write = divergence(a["write"], b["write"])
    state = divergence(a["rows"], b["rows"])
    load = divergence(a["rows"][:, 10:14], b["rows"][:, 10:14])
    require(state is None or (write is not None and state > write), "unexplained physical fork")
    require(load is None or (state is not None and load >= state), "load before state")
    approvals = []
    for trace in (a["landing_log"], b["landing_log"]):
        approvals.append({int(t[0]): t for t in trace})
    differences = sorted(k for k in set(approvals[0]) & set(approvals[1])
                         if approvals[0][k][7] != approvals[1][k][7])
    decision = differences[0] if differences else None
    at_gate = None
    if decision is not None and (write is None or decision <= write):
        u, v = (gate[decision] for gate in approvals)
        if np.array_equal(u[:7], v[:7]) and np.array_equal(u[8:10], v[8:10]):
            at_gate = dict(tick=decision, leg=int(u[3]), step=int(u[4]), previous_n=u[8],
                           current_n=u[9], projected_n=[u[10], v[10]],
                           allowed=[bool(u[7]), bool(v[7])])
    return dict(write=write, state=state, load=load, first_opposite_gate=at_gate)


def audit(root, index):
    old = root/f"xe0{index+1}"
    new = root/f"xf0{index}"
    plans = []
    reports = []
    for folder in (old, new):
        report = read(folder/"checks/domains.json")
        path = folder/"plans"/(folder.name+".json")
        require(fingerprint(path) == report["plan"], "modified development plan")
        plans.append(read(path))
        reports.append({r["condition"]+"--"+role: s for r in report["rows"]
                        for role, s in r["scores"].items()})
    out = []
    for a, b in zip(*plans, strict=True):
        name = a["name"]
        original = {k: v for k,v in a.items() if k not in ("command_history","guarded_landing")}
        require(fixed_support(original) == b, "unexpected comparison inputs")
        left, right = (folder/"results"/(name+".npz") for folder in (old,new))
        scores = [r[name] for r in reports]
        for path, score in zip((left,right), scores):
            require(fingerprint(path) == score["sha256"], "modified result")
        with np.load(left, allow_pickle=False) as x, np.load(right, allow_pickle=False) as y:
            result = compare(x,y)
        out.append(dict(name=name, passed=[s["passed"] for s in scores], **result))
    return out


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("index", type=int, choices=(1,2,3))
    args = parser.parse_args()
    result = audit(args.root, args.index)
    path = args.root/f"xf0{args.index}/checks/overlay.json"
    path.write_text(json.dumps(result, indent=1, allow_nan=False, default=lambda x:x.item())+"\n")
    for row in result:
        if row["write"] is not None or row["first_opposite_gate"]:
            print(row)
