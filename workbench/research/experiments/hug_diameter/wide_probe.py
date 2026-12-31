"""Capture per-tick solved contacts without changing the D100 replay verdict."""
import argparse
import json
from pathlib import Path

import numpy as np
from . import physics


class Contacts(physics.Diagnostics):
    def start(self, robot, places, device, topology):
        super().start(robot, places, device, topology)
        self.contacts = []
        self.frames = []

    def sample(self, k, rc, bad, rules, xyz, orientation, pos, quat, *args):
        import torch
        super().sample(k, rc, bad, rules, xyz, orientation, pos, quat, *args)
        self.frames.append(torch.cat((pos, quat), dim=-1).cpu().numpy())
        is_object = rc['valid_mask'] & ((rc['link_a'] == self.object_idx) | (rc['link_b'] == self.object_idx))
        lane, idx = is_object.nonzero(as_tuple=True)
        pair = torch.column_stack([lane, torch.full_like(lane,k)] + [
            rc[key][lane, idx] for key in ('link_a', 'link_b', 'position', 'normal', 'force_a', 'penetration')])
        self.contacts.append(pair.cpu().numpy())

    def finish(self, rows):
        super().finish(rows)
        steps = max(row['tick'] for row in rows) + 1
        self.raw = dict(ticks=np.arange(steps), links=self.links, poses=np.stack(self.frames[:steps],axis=1),
                        samples=self.samples[:steps].cpu().numpy().transpose(1,0,2),
                        joints=self.joint_history[:steps].cpu().numpy().transpose(1,0,2),
                        commands=self.commands[:,:steps],
                        contacts=np.concatenate(self.contacts[:steps]), object_index=self.object_idx,
                        link_ids=json.dumps(self.names),
                        contact_fields='lane,tick,A,B,x,y,z,nx,ny,nz,fxA,fyA,fzA,depth',
                        last_ticks=[r['tick'] for r in rows])


def run(path, output, *, policy=physics.POLICY/'manifest.json', urdf=physics.URDF, planted=False):
    from elesim_sim.simulation.hold_evaluation import SETTINGS
    settings = json.loads(policy.read_text())
    cylinder, rows, q = physics.load_cases(path, settings)
    if len(rows)>32 or output.exists() or output.with_suffix('.npz').exists():
        raise ValueError('Contact traces need a fresh name and at most 32 lanes')
    diagnostics = Contacts(q)
    physics.replay_cases(urdf, settings, rows, q, cylinder=cylinder, diagnostics=diagnostics,
                         free=planted, planted=planted)
    with output.with_suffix('.npz').open('xb') as stream:
        np.savez_compressed(stream, **diagnostics.raw)
    with output.open('x') as f:
        json.dump(dict(input_sha256=physics.digest(path), policy_sha256=physics.digest(policy),
                       urdf_sha256=physics.digest(urdf), diameter_mm=cylinder.diameter_mm,
                       settings=SETTINGS, seed=71, free=planted, rows=rows,
                       stance='planted_feedback' if planted else None, **diagnostics.metadata), f,
                  indent=2, allow_nan=False)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('path', type=Path)
    p.add_argument('output', type=Path)
    p.add_argument('--planted', action='store_true')
    run(**vars(p.parse_args()))
