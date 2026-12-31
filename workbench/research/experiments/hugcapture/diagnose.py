"""Select each historical failure and closest same-command successful offset."""
import csv
import json
import shutil
from pathlib import Path
import numpy as np

e=Path('workbench/evidence/generated')
out=e/'hugcapture/diagnosis'
out.mkdir(exist_ok=True,parents=True)
for name in ['cases.json','commands.npy']:
    shutil.copyfile(e/'d100-grid-20261213'/name,out/name)
rows=list(csv.DictReader((e/'d100-free-offsets-20261213/trials.csv').open()))
xy=np.array([[r['actual_x_mm'],r['actual_y_mm']] for r in rows],float)
pairs=[]
for i,r in enumerate(rows):
    if r['reason']=='success':
        continue
    j=min((j for j,s in enumerate(rows) if s['point']==r['point'] and s['reason']=='success'),
          key=lambda j:np.linalg.norm(xy[i]-xy[j]))
    pairs.extend([i,j])
(out/'subset.json').write_text(json.dumps(pairs))
