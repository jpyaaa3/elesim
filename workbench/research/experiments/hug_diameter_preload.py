"""Test early switching to D150 plus six degrees of extra jaw preload.

Declared primary counterfactual: use the original D150 motion through D152.5.
D100 relief is a separate control. The v1 results stay frozen.
"""
from pathlib import Path
import sys

from .hug_diameter import wide_blind as blind
from .hug_diameter import wide_design as design
from .hug_diameter.library import command_hash


def experiments(planner, d, samples):
    for row, original in blind.experiments(planner, d, samples):
        for mode in ('d150', 'relief'):
            sol = dict(q_deg=row['q_deg'], xy_mm=row['measured_xy_mm'])
            trial = planner.methods(d, sol, row['weights'], mode)[mode]
            yield dict(row, split='followup', family=mode, method=mode, aliases=[mode],
                       commands_sha256=command_hash(trial)), trial
        if d != 150.1:
            yield dict(row, split='followup'), original


if __name__ == '__main__':
    prior, root = map(Path, sys.argv[1:])
    planner = design.Planner(prior)
    for d in (150.1, 151.3, 152.49):
        samples, info = blind.points(planner, d)
        design.write(root, f'preload-{d:g}', d, experiments(planner, d, samples),
                     sampling_seed=blind.SEED, generator_sha256=design.digest(Path(__file__)), **info)
