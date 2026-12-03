"""Deterministic original CTS left-command sweep with 100 Hz foot-floor loads."""
from pathlib import Path

import numpy as np
from go2_cts_actor import CTSActor
from go2_cts_rollout import Plant, collect
import go2_flat_ab as ab
from types import SimpleNamespace


def main():
    speeds = [.05, .08, .12, .16, .20, .25, .30, .40, .50]
    plant = Plant(len(speeds))
    actor = CTSActor.from_export(Path(__file__).with_name(ab.FILES['cts'][0])).eval()
    data, _ = collect(plant, SimpleNamespace(actor=actor), [(1,s,0.) for s in speeds],
                      300, 150, 100, evaluation=True)
    np.savez_compressed('sweep.npz', **data)


if __name__ == '__main__':
    main()
