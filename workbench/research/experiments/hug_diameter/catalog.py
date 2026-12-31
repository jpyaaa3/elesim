"""Offline lookup over earlier fixed-body replays. Never report it as a blind trial."""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

from .library import Library
from .publication import write


class Catalog:
    """Use the measured phase path, then a measured brace alternative if necessary."""

    def __init__(self, directory):
        self.phase = Library(directory,method='phase')
        self.brace = Library(directory,method='brace')

    def resolve_many(self,xy,diameter_mm):
        # An alternative must have its own exact-centre positive observation.
        decisions = self.phase.resolve_many(xy,diameter_mm,verified_only=True)
        unresolved = [i for i,r in enumerate(decisions) if not r['available']
                      and r['reason'].startswith(('failed_replay_', 'no_exact_replay'))]
        if unresolved:
            alternatives = self.brace.resolve_many([xy[i] for i in unresolved],diameter_mm,verified_only=True)
            for i, candidate in zip(unresolved,alternatives,strict=True):
                if candidate['available']:
                    candidate['phase_rejection'] = decisions[i]['reason']
                    decisions[i] = candidate
        return decisions

    def resolve(self,x_mm,y_mm,diameter_mm):
        return self.resolve_many([[x_mm,y_mm]],diameter_mm)[0]


def audit(directory,output):
    selector=Catalog(directory)
    report=[]
    for d,method in sorted(selector.phase.evidence):
        if method!='phase':
            continue
        points=selector.phase.evidence[d,method]
        solutions=selector.resolve_many([r['xy_mm'] for r in points],d)
        rows=[]
        for sample, result in zip(points,solutions,strict=True):
            if result['available'] and not (result['success'] and result['replayed']):
                raise ValueError('No positive replay for selected path')
            rows.append(dict(point=sample['point'],rank=sample['rank'],xy_mm=sample['xy_mm'],
                             reason=result['reason'],method=result['method'],available=result['available'],
                             source=result.get('evidence',{}).get('report_sha256'),
                             lane=result.get('evidence',{}).get('lane')))
        counts=Counter(r['method'] if r['available'] else r['reason'] for r in rows)
        report.append(dict(diameter_mm=d,counts=counts,rows=rows))
        print(d,dict(counts),flush=True)
    if not report:
        raise ValueError('No prior evidence')
    write(output,dict(scope='Retrospective exact lookup only, fixed body',slices=report))


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('directory',type=Path)
    p.add_argument('output',type=Path)
    audit(**vars(p.parse_args()))
