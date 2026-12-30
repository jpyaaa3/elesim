"""Inspect simulated motor effort and wall contact in the deep press experiment."""
from pathlib import Path
import csv
import json
import math
import statistics as st
import sys

out = Path(__file__).resolve().parents[4]/'workbench/evidence/generated/arm-exploration'
prefix = sys.argv[1] if len(sys.argv)>1 else 'genesis-deep'
scene = json.loads((out/(prefix+'.json')).read_text())
frames = scene['frames']
with (out/(prefix+'-effort.csv')).open() as f:
    rows = [list(map(float,row)) for row in list(csv.reader(f))[1:]]
k = 7.3/4.4
def currents(row):
    t, linear, roll, *nodes = row
    return [1000*linear/(-math.radians(2000)*k),1000*roll/(2*k),
            1000*st.mean(nodes[:5])/(10.6/4.4),-1000*st.mean(nodes[5:])/k]

with (out/(prefix+'-current.csv')).open('w') as f:
    w = csv.writer(f)
    w.writerow(['seconds','linear_mA','roll_mA','bend1_mA','bend2_mA'])
    w.writerows([r[0],*currents(r)] for r in rows)
print('max individual node mA',max(abs(x)*1000/(10.6/4.4 if j<5 else k) for r in rows for j,x in enumerate(r[3:])))
print('first new contacts', {name:min(f['t'] for f in frames if name in f['hits']) for name in set(n for f in frames for n in f['hits'])})
for t in [8,9,10,11,12,13,14,frames[-1]['t']]:
    group = [f for f in frames if t-.4 < f['t']<=t]
    if not group:continue
    f=group[-1]
    print(f['t'],round(1000*(f['q'][0]+.08+f['q'][-1])),[round(x,2) for x in f['ab']],round(sum(f['ab']),1),f['hits'],round(st.mean(a['N'] for a in group),2))
    print('peak', [round(max(map(abs,col))) for col in zip(*(currents(r) for r in rows if r[0]<=t))], 'last',list(map(round,currents(rows[round(t*250)-1]))))
