"""Hugmap terminal-pose curriculum, independent of research/Pilot packages.

The table contains static planar candidates, not proven trajectories or lifts.
It supplies training resets only. Evaluation can still start at Home with an
independently specified object pose. Angles in the source are section totals;
the waypoint interface uses per-node angles.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from .configs.loader import ConfigError


def node0_frame(urdf: Path, cfg) -> np.ndarray:
    """World frame before the first bend, using the installed URDF origins."""
    root = ET.parse(urdf).getroot()
    joints = {j.find("child").get("link"): j for j in root.findall("joint")}
    first = root.find(f"joint[@name='{cfg.arm.bend_joints[0]}']")
    child = first.find("child").get("link")
    chain = []
    while child in joints:
        joint = joints[child]
        chain.append(joint)
        child = joint.find("parent").get("link")
    frame = np.eye(4)
    frame[:3, 3] = cfg.scene.go2.spawn_xyz
    values = {
        cfg.arm.linear_joint: cfg.start_pose.hugmap.linear_m * cfg.arm.linear_axis_sign,
        cfg.arm.roll_joint: cfg.start_pose.hugmap.roll_rad * cfg.arm.roll_axis_sign,
    }
    for joint in reversed(chain):
        origin = joint.find("origin")
        transform = np.eye(4)
        if origin is not None:
            transform[:3, 3] = np.fromstring(origin.get("xyz", "0 0 0"), sep=" ")
            transform[:3, :3] = Rotation.from_euler(
                "xyz", np.fromstring(origin.get("rpy", "0 0 0"), sep=" ")
            ).as_matrix()
        frame = frame @ transform
        value = values.get(joint.get("name"), 0.0)
        axis = joint.find("axis")
        if axis is not None and value:
            direction = np.fromstring(axis.get("xyz"), sep=" ")
            motion = np.eye(4)
            if joint.get("type") == "prismatic":
                motion[:3, 3] = direction * value
            else:
                motion[:3, :3] = Rotation.from_rotvec(direction * value).as_matrix()
            frame = frame @ motion
    return frame


class HugmapGoals:
    def __init__(self, cfg, bundle_dir: Path, device):
        self.cfg = cfg
        settings = cfg.start_pose.hugmap
        path = Path(settings.candidates_path).expanduser() if settings.candidates_path else (
            Path(__file__).parent / "configs" / "hugmap_goals.json")
        raw = json.loads(path.read_text())
        if raw.get("schema_version") != 1 or raw.get("columns") != [
                "diameter_mm", "x_node0_mm", "y_node0_mm", "seg1_deg", "seg2_deg", "mu_min"]:
            raise ConfigError("unsupported hugmap goal table")
        if cfg.arm.n_seg != 5 or not cfg.scene.go2.base_fixed:
            raise ConfigError("Hugmap curriculum requires five nodes/section and a fixed base")
        # A changed mechanism must not silently reuse old contact solutions.
        for name, digest in raw["geometry_sources"].items():
            source = bundle_dir / name
            if not source.is_file() or hashlib.sha256(source.read_bytes()).hexdigest() != digest:
                raise ConfigError(f"Hugmap geometry differs from model bundle: {name}")
        rows = np.asarray(raw["rows"], dtype=float)
        if rows.ndim != 2 or rows.shape[1] != 6 or not np.isfinite(rows).all():
            raise ConfigError("Hugmap rows must be finite six-column candidates")
        lo, hi = cfg.arm.limits.linear_m
        rlo, rhi = cfg.arm.limits.roll_rad
        if not lo <= settings.linear_m <= hi or not rlo <= settings.roll_rad <= rhi:
            raise ConfigError("Hugmap Linear/Roll exceeds mechanism limits")
        if abs(cfg.arm.bend_axis_sign) != 1:
            raise ConfigError("Hugmap requires a unit bend axis sign")
        q = np.radians(rows[:, 3:5]) / cfg.arm.n_seg / cfg.arm.bend_axis_sign
        keep = ((rows[:, 5] >= 0) & (rows[:, 5] <= settings.mu_max)
                & (np.abs(rows[:, 3:5]).min(axis=1) >= settings.min_bend_deg)
                & (np.abs(q).max(axis=1) <= cfg.arm.limits.bend_per_node_rad))
        cap = cfg.arm.limits.curl_limit_per_node_rad
        if cap is not None:
            keep &= np.abs(cfg.arm.limits.theta1_curl_weight * q[:, 0] + q[:, 1]) <= cap
        rows, q = rows[keep], q[keep]
        frame = node0_frame(bundle_dir / cfg.scene.urdf_relpath, cfg)
        # Reference plane at roll=0 is (local Z, local X), not world XY.
        # Applying the actual URDF roll mirrors +/-90 without a sign guess.
        local = np.column_stack((rows[:, 2], np.zeros(len(rows)), rows[:, 1])) / 1000
        positions = local @ frame[:3, :3].T + frame[:3, 3]
        goals = np.column_stack((np.full(len(q), settings.linear_m),
                                 np.full(len(q), settings.roll_rad), q))
        self.goals = torch.tensor(goals, dtype=torch.float32, device=device)
        self.positions = torch.tensor(positions, dtype=torch.float32, device=device)
        self.rows = rows
        self.device = device
        self.c_fraction = settings.c_fraction
        self.source_sha256 = raw["source_sha256"]
        self._pools = {}
        for radius in cfg.object.radius_choices():
            diameter = radius * 2000
            for shape in ("S", "C"):
                is_c = rows[:, 3] * rows[:, 4] > 0
                match = np.isclose(rows[:, 0], diameter, atol=1e-5, rtol=0)
                match &= is_c if shape == "C" else ~is_c
                self._pools[(round(radius, 8), shape)] = torch.tensor(
                    np.flatnonzero(match), device=device, dtype=torch.long)
            if not any(self._pools[(round(radius, 8), s)].numel() for s in ("S", "C")):
                raise ConfigError(f"No Hugmap goals for built radius {radius:g} m")

    def sample(self, radii: torch.Tensor, *, randomise: bool, generator=None):
        """Sample conditions by shape, so the small C set is not drowned out."""
        ids = torch.zeros(len(radii), device=self.device, dtype=torch.long)
        matched = torch.zeros(len(radii), device=self.device, dtype=torch.bool)
        for radius in self.cfg.object.radius_choices():
            mask = torch.isclose(radii, radii.new_tensor(radius), atol=1e-7, rtol=0)
            matched |= mask
            count = int(mask.sum())
            if not count:
                continue
            s_pool = self._pools[(round(radius, 8), "S")]
            c_pool = self._pools[(round(radius, 8), "C")]
            if not randomise:
                pool = s_pool if s_pool.numel() else c_pool
                # The planar table omits Go2 and the lift sweep. Prefer less
                # proximal folding for the first rung; physical lift testing,
                # not this heuristic, decides whether it can succeed.
                candidates = self.rows[pool.cpu().numpy()]
                score = candidates[:, 5] + self.cfg.start_pose.hugmap.proximal_bend_weight * np.abs(candidates[:, 3])
                ids[mask] = pool[int(np.argmin(score))]
                continue
            choose_c = torch.rand(count, device=self.device, generator=generator) < self.c_fraction
            picks = torch.empty(count, device=self.device, dtype=torch.long)
            for use_c, pool in ((False, s_pool), (True, c_pool)):
                if not pool.numel():
                    pool = c_pool if c_pool.numel() else s_pool
                selected = choose_c == use_c
                draws = torch.randint(len(pool), (int(selected.sum()),),
                                      device=self.device, generator=generator)
                picks[selected] = pool[draws]
            ids[mask] = picks
        if not bool(matched.all()):
            raise ConfigError("Hugmap sampling requested an unbuilt cylinder radius")
        return self.goals[ids], self.positions[ids], ids

    def describe(self):
        return {
            "source_sha256": self.source_sha256,
            "candidate_count": len(self.rows),
            "c_fraction": self.c_fraction,
            "scope": "static planar candidates; no approach/lift certification",
            "pools": {f"{radius:g}/{shape}": len(pool)
                      for (radius, shape), pool in self._pools.items()},
        }

    def start(self, goals: torch.Tensor, home: torch.Tensor, t: torch.Tensor):
        """Staged reset poses; these are curriculum starts, not certified paths."""
        n = len(goals)
        straight = home.expand(n, -1).clone()
        straight[:, 2:] = 0
        rolled = straight.clone()
        rolled[:, 1] = goals[:, 1]
        reached = rolled.clone()
        reached[:, 0] = goals[:, 0]
        points = torch.stack((home.expand(n, -1), straight, rolled, reached, goals), dim=1)
        u = (t.reshape(-1) * 4).clamp(0, 4)
        leg = u.floor().long().clamp(max=3)
        row = torch.arange(n, device=goals.device)
        a, b = points[row, leg], points[row, leg + 1]
        return a + (u - leg).unsqueeze(-1) * (b - a)
