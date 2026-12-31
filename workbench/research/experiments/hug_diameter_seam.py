"""Follow-up to a frozen holdout miss. Never add these to the v1 scores."""
from pathlib import Path
import sys

from .hug_diameter import wide_blind as blind
from .hug_diameter import wide_design as design
from .hug_diameter.library import command_hash

# Change the start of lateral support from 172.5 to just above 172 mm.
# Evaluate the same previously failed inputs and two unseen strata.
DIAMETERS = (172.4, 172.23, 172.49)


def experiments(planner, d, samples):
    for row, original in blind.experiments(planner, d, samples):
        sol = dict(q_deg=row['q_deg'], xy_mm=row['measured_xy_mm'])
        mode = 'lateral_seat'
        trial = planner.methods(d, sol, row['weights'], mode)[mode]
        yield dict(row, split='followup', family=mode, method=mode, aliases=[mode],
                   commands_sha256=command_hash(trial)), trial
        if d != 172.4:
            yield dict(row, split='followup'), original


if __name__ == '__main__':
    prior, root = map(Path, sys.argv[1:])
    planner = design.Planner(prior)
    for d in DIAMETERS:
        samples, info = blind.points(planner, d)
        design.write(root, f'seam-{d:g}', d, experiments(planner, d, samples),
                     sampling_seed=blind.SEED, generator_sha256=design.digest(Path(__file__)), **info)
