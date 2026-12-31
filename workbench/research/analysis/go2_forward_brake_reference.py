"""Extract one physically recorded, repeatable two-landing stop as a joint reference."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np


def export(directory, policy_path, out):
    with (directory/'scores.csv').open() as stream:
        rows = list(csv.DictReader(stream))
    candidates = [
        (float(row['slip_m']), index) for index, row in enumerate(rows)
        if row['hold_s'] and max(abs(float(row[k])) for k in ('stop_error_m','error_m')) <= .05
        and float(row['second_landing_s']) > float(row['first_landing_s']) >= 0
    ]
    _, index = min(candidates)
    chosen = rows[index]
    with np.load(directory/'brake-joints.npz') as trace:
        joints = trace['joints'][:,index]
    out.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(out/'joints.npz', joints=joints, source=int(chosen['source']),
                        idle=int(chosen['idle_tick']), slip_m=float(chosen['slip_m']))
    policy = json.loads(policy_path.read_text())[0]
    policy['joint_tracking'] = [30.,30.,25.,.6,.6,.5]
    (out/'seed.json').write_text(json.dumps(policy, indent=2))
    print(chosen['source'], chosen['idle_tick'], chosen['slip_m'])


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('directory','policy','out'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    export(args.directory, args.policy, args.out)
