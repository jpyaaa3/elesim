"""Nominate the Home forward crawl on paired movement gates and preserve Capture."""
import argparse
import csv
import hashlib
import json
from pathlib import Path


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('stages','trial','export','output'):
        parser.add_argument(name,type=Path)
    args=parser.parse_args()
    stages=json.loads(args.stages.read_text())
    counts={}
    for name,expected in [('matched',40),('independent',32)]:
        with (args.trial/name/'paired.csv').open() as f:
            rows=list(csv.DictReader(f))
        if len(rows)!=expected or len({(r['pose'],r['yaw'],r['ticks']) for r in rows})!=expected:
            raise ValueError('Missing or repeated trial condition')
        capture=[r for r in rows if r['pose']=='capture']
        home=[r for r in rows if r['pose']=='home']
        if len(capture)!=len(home) or any(r['candidate']!=r['previous'] for r in capture):
            raise ValueError('The protected capture results changed')
        counts[name]=[sum(r[key]=='True' for r in home) for key in ('previous','candidate')]
    selected=(counts['matched'][1]>counts['matched'][0] and counts['independent'][1]>=counts['independent'][0])
    if selected:
        contract=json.loads((args.export/'contract.json').read_text())
        if contract['speed_m_s']!=.025 or contract['axis']!='x' or contract['rollout_max_action_error']>1.e-6:
            raise ValueError('Selected export does not match the tested forward crawl')
        stages['forward-crawl'].update(export=str((args.export/'actor.pt').resolve()),
                                       fixed_gait_contract=str((args.export/'contract.json').resolve()))
    args.output.mkdir(exist_ok=True)
    (args.output/'stages.json').write_text(json.dumps(stages,indent=2)+'\n')
    actor=Path(stages['forward-crawl']['export'])
    (args.output/'nomination.json').write_text(json.dumps(dict(home_passes_previous_candidate=counts,
          new_home_selected=selected,actor=str(actor),actor_sha256=hashlib.sha256(actor.read_bytes()).hexdigest()),indent=2)+'\n')


if __name__=='__main__':
    main()
