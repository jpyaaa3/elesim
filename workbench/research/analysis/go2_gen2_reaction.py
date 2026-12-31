"""Vertical load accounting at rest only. Different equilibria are not policy pairs."""
import json
from pathlib import Path
import sys

import numpy as np

from .go2_gen2_ideal import require, digest, write_json, ideal_plan
from .go2_gen2_shortlist import ROLES


def equilibrium(rows, weight):
    require(rows.ndim == 2 and rows.shape[1] >= 14 and len(rows) >= 101
            and np.isfinite(rows[:, :14]).all() and np.isfinite(weight) and weight > 0,
            "missing reaction data")
    def snapshot(a):
        front, rear = a[:2].sum(), a[2:].sum()
        return dict(front_n=float(front), rear_n=float(rear), total_n=float(front + rear),
                    error_n=float(front + rear - weight))

    # Keep failures visible. Dynamic ground reaction does not measure static weight.
    hold = rows[-100:]
    settled = bool(np.all(hold[:, 9] == 1) and not np.any(hold[:, 7:9]))
    return dict(start=snapshot(rows[0, 10:14]) if rows[0, 9] == 1 else None,
                end=snapshot(hold[:, 10:14].mean(axis=0)) if settled else None)


def summarize(items):
    result = {}
    for moment in ("start", "end"):
        measured = [v[moment] for v in items.values() if v[moment] is not None]
        result[moment] = dict(missing=[k for k,v in items.items() if v[moment] is None],
                              count=len(measured))
        if measured:
            for field in ("front_n", "rear_n", "total_n", "error_n"):
                values = [v[field] for v in measured]
                result[moment][field] = [float(x) for x in (min(values), np.median(values), max(values))]
    return result


def audit(root, learned=False):
    pair = ("foundation02", "support12") if learned else ("ideal01", "walkload07")
    roles = sorted(ROLES) if learned else ["base"]
    report = {}
    mass = None
    for job in reversed(pair):
        folder = root/("jobs-"+job)/"optimized/work/trials"
        files = json.loads((folder/"receipt.json").read_text())["files"]
        for role in roles:
            items = {}
            for case in ideal_plan():
                name = case["name"]
                prefix = role+"-" if learned else "gravity-" if job == "walkload07" else ""
                path = folder/"results"/(prefix+name+".npz")
                require(digest(path) == files[path.name], "changed reaction source")
                with np.load(path) as z:
                    spec = json.loads(str(z["case"]))
                    require(spec["name"] == path.stem and spec["key"] == case["key"]
                            and spec["n"] == case["n"] and spec["tail"] == 220
                            and spec.get("gen2_screen", "base") == role
                            and spec.get("gen2_walk_support") == ("gravity" if job == pair[1] else None),
                            "wrong arm or command")
                    if job == pair[1]:
                        if mass is None:
                            mass = z["g2_mass"]
                        np.testing.assert_array_equal(mass, z["g2_mass"])
                    items[name] = equilibrium(z["rows"], float(mass.astype(float).sum())*9.81)
            report[job+"-"+role] = dict(summary=summarize(items), cases=items)
    out = dict(weight_n=float(mass.astype(float).sum())*9.81, runs=report)
    write_json(root/("jobs-"+pair[1])/"equilibrium.json", out)
    return out


if __name__=="__main__":
    data = audit(Path(sys.argv[1]), sys.argv[2:] == ["--learned"])
    print("weight N", data["weight_n"])
    for label, run in data["runs"].items():
        print(label, run["summary"]["end"])
