"""Publish fresh public four-axis practice inputs, without any actor or rollout."""
import json
from pathlib import Path

import numpy as np

from ..experiments.go2_gen2_grip_sweep import SPEED
from ..experiments.go2_gen2_surface_phase_path import commanded_path, trajectory
from .go2_gen2_brake_panel import _inputs, _read
from .go2_gen2_stage_two_development import COMMANDS, scene_id
from .go2_gen2_surface_grip_practice import phase_scene_id
from .go2_gen2_surface_schedule import _nominal, digest, scenes


_PANEL = "6097dacd71a19bfa444c9f908cc3e768e25bff4cc2dbe43c89ff5fb26058e413"
_ORIGINAL = {
    226101: "90e35555dd85e727bcacd8f5e2481f2172d243f12dfff29bc0bb237dc135afb6",
    226102: "8399c39420234b23c2b5edaea52500fc0d3bbd25738d00a2c0e7ce5fcaa614e7",
}


def _inventory(root):
    _, seen, _ = _inputs(root)
    panel = _read(root/"v2-panel782"/"public.json", _PANEL)
    ids = [scene_id(c) for c in panel]
    if (len(ids) != 16 or len(set(ids)) != 16 or ids != [c["scene"] for c in panel]
            or not set(ids[:8]) <= seen or set(ids[8:]) & seen or len(seen) != 1528):
        raise ValueError("incomplete public practice history")
    return seen | set(ids)


def _record(row, previous, seen):
    # Neither direction nor material, stroke, geometry, assembly or controller
    # may change. Only the release, initial dwell and derived hashes change.
    fixed = dict(row, n=previous["n"], scene=previous["scene"],
                 gen2_carry=dict(row["gen2_carry"], certificate=previous["gen2_carry"]["certificate"]))
    if "gen2_brake_sweep" in fixed:
        fixed["gen2_brake_sweep"] = previous.get("gen2_brake_sweep")
    dr, nom = phase_scene_id(row), _nominal(row)["scene"]
    if (fixed != previous or previous["scene"] not in seen or row["scene"] != dr
            or nom == dr or {dr, nom} & seen or row["n"] == previous["n"]):
        raise ValueError("changed physical inputs or exposed phase practice")
    seen.update((dr, nom))
    full = commanded_path(row)
    arm = trajectory(row)
    n = row["n"]
    if not np.array_equal(full[181:181+len(arm)], arm):
        raise ValueError("different commanded arm path")
    item = dict(key=row["key"], scene=dr, nominal_scene=nom, release=n, release_slot=n//2 % 24,
                post_ticks=max(0, len(arm)-1-n))
    if item["post_ticks"]:
        stamp = row["gen2_brake_sweep"]
        # First 240 ms of commanded braking, including the transition to zero.
        fraction = abs(np.diff(arm[n-1:n+24], axis=0))*100 / SPEED
        if (stamp["profile"] != "phase790" or stamp["post_ticks"] != item["post_ticks"]
                or fraction.shape != (24, 4) or fraction.min() <= .19):
            raise ValueError("missing four-axis braking motion")
        item.update(return_phase=(n-stamp["start"])/row["gen2_probe"]["half_ticks"],
                    minimum_command_fraction_240ms=float(fraction.min()))
    return item


def build(root):
    """Check both signed-input candidates against one common exposure set."""
    root = Path(root)
    seen = _inventory(root)
    summary = dict(study_only=True, training=False, promote=False, profile="phase790",
                   prior=len(seen), prior_sha256=digest(sorted(seen)), inputs={}, groups={})
    inputs = {}
    for seed, pin in _ORIGINAL.items():
        name = f"{seed}-grip.json"
        previous = _read(root/"v2-practice764"/name, pin)
        rows = scenes(seed, 2, exposed=seen, four_axis=True, phase_varied=True)
        group = [_record(c, p, seen) for c, p in zip(rows, previous, strict=True)]
        if sum(bool(item["post_ticks"]) for item in group) != 4:
            raise ValueError("unbalanced braking exposure")
        inputs[name] = rows
        summary["inputs"][name] = dict(sha256=digest(rows), previous_sha256=pin,
                                       ticks=sum(c["n"]+c["tail"] for c in rows)*2, pairs=len(rows))
        summary["groups"][str(seed)] = group
    records = [r for group in summary["groups"].values() for r in group]
    late = [r for r in records if r["post_ticks"]]
    if (len(seen) != 1568 or len({r["release_slot"] for r in records}) != 16
            or {r["key"] for r in late} != set(COMMANDS) or len({r["return_phase"] for r in late}) != 8):
        raise ValueError("incomplete practice phase coverage")
    return inputs, summary


def write(root):
    """Create a fresh directory only after all checks have succeeded."""
    inputs, summary = build(root)
    folder = Path(root)/"v2-phase790"
    folder.mkdir()
    for name, value in (inputs | {"summary.json": summary}).items():
        with (folder/name).open("x") as f:
            json.dump(value, f, sort_keys=True, allow_nan=False)
    return summary["inputs"]
