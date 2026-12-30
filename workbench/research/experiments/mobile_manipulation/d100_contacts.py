"""Save the solved, post-step frames seen by HoldEvaluation for offline diagnosis."""
from collections import defaultdict

import numpy as np

from elesim_sim.simulation.genesis.solved_contacts import read_contacts
from elesim_sim.simulation.hold_evaluation import array


class ContactTrace:
    def __init__(self, robot, obj, samples, dt):
        links = sorted(robot.links, key=lambda link: link.idx_local)
        assert [link.idx_local for link in links] == list(range(len(links)))
        self.indices = np.array([link.idx for link in links])
        self.names = np.array([link.name for link in links])
        self.object_ids = np.array([link.idx for link in obj.links])
        self.dt = dt
        self.frames = np.empty((samples, len(links)+1, 7), dtype=np.float64)
        self.contacts = defaultdict(list)
        self.count = 0

    def capture(self, robot, obj):
        fields = (robot.get_links_pos(), robot.get_links_quat(), obj.get_pos(), obj.get_quat())
        pair = read_contacts(robot, obj)
        if pair is None:
            raise RuntimeError('D100 diagnosis needs an unbatched Genesis contact solve')
        frame = self.frames[self.count]
        frame[:-1, :3], frame[:-1, 3:] = array(fields[0]), array(fields[1])
        frame[-1, :3], frame[-1, 3:] = array(fields[2]), array(fields[3])
        rows = pair[1]
        keep = rows['valid_mask'].reshape(-1)
        if keep.any():
            self.contacts['tick'].append(np.full(keep.sum(), self.count, dtype=int))
            for key in ('link_a', 'link_b', 'position', 'normal', 'force_a', 'penetration'):
                self.contacts[key].append(rows[key][keep].copy())
        self.count += 1
        return fields, pair

    def save(self, path):
        assert self.count == len(self.frames) and self.contacts
        # XYZ and wxyz in world coordinates, object frame last, global link IDs.
        np.savez_compressed(path, dt=self.dt, names=self.names, indices=self.indices,
                            object_ids=self.object_ids, frames=self.frames,
                            **{k: np.concatenate(v) for k, v in self.contacts.items()})
