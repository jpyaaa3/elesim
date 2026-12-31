"""Record solver init, steady-state and peak process RSS for 45×97 trials."""
from time import perf_counter
start=perf_counter()
import json
import resource
import numpy as np
from .data import OUT, OLD, read, LIB, features
from .risk import arrays, margin

def run():
    rows,cmd=read(OLD)
    xy=arrays(rows)
    t=json.loads((OUT/'frozen.json').read_text())['threshold']
    summary={'load':perf_counter()-start}
    for name,kw in [('cold',{}),('rigid',dict(lag=False,rigid=True)),('arc',dict(arc=True)),
                    ('instant',dict(lag=False)),('base',{})]:
        durations=[]
        for _ in range(1 if name=='cold' else 3):
            tick=perf_counter()
            x=np.stack([features(LIB,c,z,**kw) for c,z in zip(cmd,xy)])
            _=margin(x,xy).min(-1)<=t
            durations.append(perf_counter()-tick)
            expected='base' if name=='cold' else name
            np.testing.assert_array_equal(x,np.load(OUT/(expected+'.npy')))
        summary[name]=durations
    summary['max_rss_mib']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024
    print(summary)
    (OUT/'bench.json').write_text(json.dumps(summary))

if __name__=='__main__':
    run()
