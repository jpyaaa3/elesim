from pathlib import Path
import sys
from workbench.research.experiments.hug_diameter.library import Library
from workbench.research.experiments.hug_diameter.wide_library import WideLibrary
e=Path(sys.argv[1])/'workbench/evidence/generated'
l=Library(e/'hug-diameter-20261215/bank');print('bank',l.ds)
w=WideLibrary(e/'hug-wide-20261216/library')
print(len(w.layers),sum(len(w._layer(d)[0]) for d in w.layers))
x,y=w.planner.lattice(100)[20]['solutions'][0]['xy_mm']
v=w.resolve(x,y,100);print(v['available'],v['commands'].shape)
