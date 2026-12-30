"""Compare output-shaft effort under the experiment's equal-angle transmission."""
import csv
import json
from math import sqrt
from pathlib import Path
from statistics import mean

OUT = Path(__file__).resolve().parents[4]/'workbench/evidence/generated/arm-exploration'
WINDOWS = [('press', 2.5, 6.5), ('hold', 7, 8), ('withdraw', 8, 11.04), ('cycle', 0, 15)]


def press_work(profile, rows):
    frames = json.loads((OUT/f'genesis-{profile}.json').read_text())['frames']
    # Integrate signed actuator work with 20 ms position intervals.
    for motor, offset in [(3, 0), (4, 5)]:
        work = 0.
        for a,b in zip(frames,frames[1:]):
            if not 2.5 < b['t'] <= 6.5:
                continue
            samples = rows[round(a['t']*250):round(b['t']*250)]
            for j in range(offset,offset+5):
                work += mean(r[j+1] for r in samples)*(b['q'][j+2]-a['q'][j+2])
        print(profile, motor, 'press work J', round(work,4))


def main():
    with (OUT/'genesis-effort-summary.csv').open('w') as file:
        writer = csv.writer(file)
        writer.writerow(['profile','phase','motor','rms_Nm','peak_abs_Nm','rms_mA',
                         'peak_abs_mA','samples_with_clipped_node','samples'])
        for profile in ('wall','previous'):
            with (OUT/f'genesis-{profile}-effort.csv').open() as raw:
                rows = [list(map(float,row)) for row in list(csv.reader(raw))[1:]]
            assert len(rows) == 3750
            press_work(profile, rows)
            for phase, start, end in WINDOWS:
                for motor, offset, k in [(3,1,10.6/4.4),(4,6,7.3/4.4)]:
                    nodes = [r[offset:offset+5] for r in rows if start < round(r[0], 6) <= end]
                    # Virtual work: each node contributes 1/5 of shaft displacement.
                    torque = [mean(row) for row in nodes]
                    rms = sqrt(mean(t*t for t in torque))
                    peak = max(map(abs,torque))
                    clipped = sum(max(map(abs,row)) >= k*1486*.00269-1e-5 for row in nodes)
                    writer.writerow([profile,phase,motor,rms,peak,1000*rms/k,1000*peak/k,
                                     clipped,len(nodes)])
                    print(profile,phase,motor,round(rms,3),round(peak,3),
                          round(1000*rms/k),round(1000*peak/k),clipped)


if __name__ == '__main__':
    main()
