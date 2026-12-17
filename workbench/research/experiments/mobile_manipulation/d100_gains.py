"""Replay the 68 D100 paths with one angular gain changed per run."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

GAINS = {"base": (200., 20.), "kp_low": (160., 20.), "kp_high": (240., 20.),
         "kv_low": (200., 16.), "kv_high": (200., 24.), "repeat": (200., 20.)}
LINKS = ["housing", "wedge", *[f"node{i}" for i in range(10)], "gripper_base",
         "gripper_claw_left", "gripper_claw_right"]


def prepare(root):
    from elesim_pilot.reconstruction.hug import HugModel
    model = HugModel("payload/data/policies/hug-d100")
    with open("workbench/evidence/curated/d100_clearance_20261217.csv") as f:
        wanted = {int(r["point"]) for r in csv.DictReader(f)}
    rows = [r for r in model.capture.rows if r["point"] in wanted]
    assert len(wanted) == len(rows) == 68
    commands = np.stack([model.commands(row) for row in rows])
    bounded = np.clip(commands, model.meta["lower"], model.meta["upper"])
    assert np.max(abs(commands-bounded)) <= 1e-7
    np.savez_compressed(root/"input.npz", commands=bounded.astype("f4"),
                        rows=json.dumps(rows), policy=json.dumps(model.meta))


class Recorder:
    full_trace = True

    def __init__(self, root, name):
        self.root, self.name = root, name

    def verify_object(self, obj, cylinder):
        assert cylinder.diameter_mm == 100.

    def start(self, robot, places, device, topology):
        import torch
        self.robot = robot
        self.names = list(topology.joint_names) + ["j_gripper_base_claw_left", "j_gripper_base_claw_right"]
        self.dofs = [int(np.asarray(robot.get_joint(n).dofs_idx_local).item()) for n in self.names]
        links = {link.name: link for link in robot.links}
        self.links = [links[key].idx_local for key in LINKS]
        self.h, self.l, self.r = [links[key].idx for key in (LINKS[0], *LINKS[-2:])]
        self.trace = torch.empty((2001, len(places), 14+7*len(LINKS)+7+3), device=device)

    def joints(self, k, q, spread, flags, error, tracking):
        self.trace[k,:,:12] = q

    def sample(self, k, rc, bad, rules, xyz, orientation, pos, quat, *rest):
        import torch
        a,b = rc["link_a"],rc["link_b"]
        pair = ((a==self.h) & ((b==self.l)|(b==self.r))) | ((b==self.h) & ((a==self.l)|(a==self.r)))
        hit = rc["valid_mask"] & pair
        force = torch.where(hit, rc["force_a"].norm(dim=-1), 0.).amax(1)
        self.trace[k,:,12:] = torch.cat((
            self.robot.get_dofs_position(dofs_idx_local=self.dofs[-2:]),
            torch.cat((pos[:,self.links], quat[:,self.links]), dim=2).flatten(1),
            xyz, orientation, hit.any(1)[:,None], force[:,None], bad.any(1)[:,None]), dim=1)

    def finish(self, rows):
        t = self.trace.cpu().numpy()
        n = len(rows)
        if not np.isfinite(t).all():
            raise ValueError("Nonfinite state")
        np.savez(self.root/(self.name+".npz"), points=[r["point"] for r in rows],
                 links=LINKS, joints=self.names, gains=GAINS[self.name], q=t[:,:,:14],
                 pose=t[:,:,14:-10].reshape(2001,n,len(LINKS),7), cylinder=t[:,:,-10:-3],
                 pair_contact=t[:,:,-3].astype(bool), pair_force=t[:,:,-2], fault=t[:,:,-1].astype(bool))
        (self.root/(self.name+".json")).write_text(json.dumps(rows, allow_nan=False))
        print("finished", self.name, sum(r["reason"]=="success" for r in rows), flush=True)


def run(root, name):
    if __package__:
        from .d100_grid import replay_cases
    else:
        from d100_grid import replay_cases
    with np.load(root/"input.npz") as z:
        cmd, policy, rows = z["commands"], json.loads(z["policy"].item()), json.loads(z["rows"].item())
    gains = policy["required_physics"]["gains"]
    assert (gains["kp"], gains["kv"]) == GAINS["base"]
    gains["kp"], gains["kv"] = GAINS[name]
    print(name, gains, flush=True)
    replay_cases(Path("/opt/elesim/data/models/assemblies/zed-mini/robot.physics.urdf"),
                 policy, rows, cmd, free=True, diagnostics=Recorder(root, name))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["prepare", *GAINS])
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    if args.mode == "prepare":
        prepare(args.root)
    else:
        run(args.root, args.mode)
