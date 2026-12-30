"""Summarize only integrated states and solver contacts, not target coordinates."""
from pathlib import Path
import json
import numpy as np

OUT=Path(__file__).resolve().parents[4]/'workbench/evidence/generated/arm-exploration'


def analyze(file):
    data=json.loads(file.read_text())
    frames=data['frames']
    t=np.array([r['t'] for r in frames])
    force=np.array([r['N'] for r in frames])
    q=np.array([r['q'] for r in frames])
    angles=np.rad2deg(q[:,2:12].reshape(-1,2,5).sum(axis=2))
    xy=np.array([r['pos'][data['names'].index('gripper_base')][:2] for r in frames])*1000
    active=force>0
    hold=(t>7)&(t<=8)
    press=(t>2.5)&(t<=6.5)
    touch=set(n for r in frames if r['N']>0 for n in r['hits'])
    assert np.isfinite(q).all() and np.isfinite(force).all() and len(t)==750
    assert not active[t<1].any() and active[hold].all() and not active[t>14].any()
    assert touch=={'gripper_claw_left','gripper_claw_right'}, touch
    # Quasi-static spring component only. One register-equivalent per total bend.
    p=np.array(data['pd'])[:,0]
    error=np.abs(angles[hold]-[0,20])
    equiv=error*4096/360*p/128*2.69
    return dict(pd=data['pd'], wall_m=data['wall'],contact_links=sorted(touch),
                first_s=t[active][0],last_s=t[active][-1],
                linear_travel_mm=1000*(q[hold,0].mean()-q[0,0]),
                press_zero_samples=int((~active[press]).sum()),press_samples=int(press.sum()),
                hold_deg=angles[hold].mean(axis=0).tolist(),end_deg=angles[-1].tolist(),
                hold_N=force[hold].mean(),hold_std_N=force[hold].std(),sample_peak_N=force.max(),
                peak_time_s=t[force.argmax()],hold_lateral_mm=xy[hold,1].mean()-xy[0,1],
                end_lateral_mm=xy[-1,1]-xy[0,1],static_P_equivalent_mA=equiv.mean(axis=0).tolist())


if __name__=='__main__':
    summary={name:analyze(OUT/f'genesis-{name}.json') for name in ('wall','previous')}
    print(json.dumps(summary,indent=2))
    (OUT/'genesis-summary.json').write_text(json.dumps(summary,indent=2))
