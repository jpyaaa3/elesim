"""Evaluate one arbitrary in-triangle XY without Genesis."""
import argparse
import json
from pathlib import Path
import numpy as np

from elesim_pilot.reconstruction.hug import HugModel
from .data import OUT, LIB, features
from .risk import margin, radii, arrays
from .audit import fallback


def predict(x,y):
    model=HugModel(Path('payload/data/policies/hug-d100'))
    row,=model.solve_many([[x,y]])
    if row is None:
        raise ValueError('Pilot does not support this XY')
    commands=model.commands(row)
    xy=arrays([dict(row,rank=0)])
    f=features(LIB,commands,xy[0])[None]
    threshold=json.loads((OUT/'frozen.json').read_text())['threshold']
    m=margin(f,xy)
    bad=m.min(-1)<=threshold
    request=fallback(f,xy,threshold)
    return dict(nominal=row,nominal_pass=not bool(bad[0,0]),direction_mm=radii(bad)[0].tolist(),
                failure_indices=np.flatnonzero(bad).tolist(),check_indices=np.flatnonzero(request).tolist(),
                order='zero then 2,5,10,15,20,30 mm x 16 directions from +X toward +Y',
                scope='Screening estimate only. 30 mm is censored. No Genesis observations.')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('x',type=float)
    parser.add_argument('y',type=float)
    args=parser.parse_args()
    print(json.dumps(predict(args.x,args.y),indent=2,default=float))
