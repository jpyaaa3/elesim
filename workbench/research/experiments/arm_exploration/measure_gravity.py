"""Compare free equilibrium before and after the wall, Roll 0, B gains."""
from pathlib import Path
import csv
import json
from statistics import mean

out = Path(__file__).resolve().parents[4]/'workbench/evidence/generated/arm-exploration'
scene = json.loads((out/'genesis-gravity.json').read_text())
frames = scene['frames']
idx = scene['names'].index('gripper_base')
initial_z = scene['initial'][idx][2]
print('initial gripper z',initial_z)
with (out/'genesis-gravity-effort.csv').open() as f:
    rows = [list(map(float,row)) for row in list(csv.reader(f))[1:]]
for start, end in [(0,.02),(.98,1),(4,5),(13.28,13.30),(18,19)]:
    group = [f for f in frames if start < f['t'] <= end]
    if not group:
        continue
    samples = [r for r in rows if start < r[0] <= end]
    angles = [mean(a) for a in zip(*(f['ab'] for f in group))]
    sag = 1000*(initial_z - mean(f['pos'][idx][2] for f in group))
    print(start,end,'angles',angles,'sag mm',sag,'contact N',mean(f['N'] for f in group))
    for i, k in [(3,10.6/4.4),(8,7.3/4.4)]:
        # Project joint torques on the equal-curvature bending mode.
        tau = mean(abs(mean(r[i:i+5])) for r in samples)
        print('Nm',tau,'mA',1000*tau/k)
print('contacts',min((f['t'] for f in frames if f['hits']),default=None),
      max((f['t'] for f in frames if f['hits']),default=None))
