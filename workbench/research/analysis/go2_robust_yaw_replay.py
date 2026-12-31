"""Verify the recorded GH20 reference against its integral and GH17 cold controls."""
from argparse import ArgumentParser
import json
from pathlib import Path
import numpy as np
from ..experiments.go2_robust_handover_yaw import paired, study
from .go2_robust_acceptance_registry import read, require, fingerprint
from .go2_repair_transfer import load, analyze, segments
from .go2_robust_handover_prime import manifest, process, startup, expected_pins
from .go2_robust_acceptance_integration import clock_evidence


def check_trace(a):
    trace = a['yaw_preview']
    require(trace.ndim==2 and trace.shape[1]==7 and np.isfinite(trace).all(), 'invalid preview')
    ticks, now, target, horizon, accel, delta, rate = trace.T
    k = ticks.astype(int)
    require(np.array_equal(ticks,k) and np.all(np.diff(k)>0)
            and np.all((k>=0)&(k<min(a['k'],410))), 'bad clock')
    np.testing.assert_array_equal(a['u'][k,2],target)
    np.testing.assert_array_equal(a['owner'][k],1)
    np.testing.assert_array_equal(horizon,.12)
    np.testing.assert_array_equal(accel,3.)
    # Independent integration as a trapezoid until saturation and rectangle afterwards.
    reached = now+np.clip(target-now,-accel*horizon,accel*horizon)
    ramp = abs(reached-now)/accel
    np.testing.assert_allclose(rate,reached,atol=1.e-12,rtol=0)
    np.testing.assert_allclose(delta,.5*(now+reached)*ramp+(horizon-ramp)*reached,atol=1.e-12,rtol=0)
    return k


def difference(x,y):
    stop=min(len(x),len(y))
    rows=np.flatnonzero(np.any(x[:stop]!=y[:stop],axis=1))
    return int(rows[0]) if len(rows) else None


def compare(a,b):
    ticks=check_trace(a)
    for field in ('arm0','mu','stand','u','solver_spec'):
        np.testing.assert_array_equal(a[field],b[field])
    np.testing.assert_array_equal(a['solver_spec'],[4096,4,.02,12])
    first=int(ticks[0]) if ticks.size else a['k']
    for field,end in [('write',first),('rows',first+1),('source',first)]:
        np.testing.assert_array_equal(a[field][:end],b[field][:end])
    output=difference(a['write'][:,7:],b['write'][:,7:])
    state=difference(a['rows'][:,1:56],b['rows'][:,1:56])
    require(state is None or output is not None and state>output,'state changed before output')
    status,events,_=analyze(a)
    return dict(preview_ticks=ticks.tolist(),first_output=output,first_state=state,
                applied=bool(ticks.size and output is not None and state is not None),
                status=status,events=events,clock=clock_evidence(a,'hybrid'),
                segments=list(segments(a)),baseline=list(segments(b)))


def audit(root):
    folder=root/'gh20'
    plan=folder/'plans/gh20.json'
    cases=read(plan)
    require(cases==study(root.parent/'go2-repair-1215g1'),'changed cases')
    paired(cases)
    report=dict(process=process(folder,20,plan),public_only=True,cases=[])
    for c in cases:
        name='results/'+c['name']+'.npz'
        ref=name.replace('study-Yaw-','study-Prime-')
        for job,path in [('gh17',ref),('gh20',name)]:
            require(fingerprint(root/job/path)==manifest(root/job/'logs'/(job+'.outputs'))[path],'hash mismatch')
        b,a=load(root/'gh17'/ref),load(folder/name)
        require(a['case']==c and str(a['study_plan_sha256'])==fingerprint(plan),'unregistered run')
        pins=expected_pins(folder,20,json.loads(str(b['pins'])))
        require(json.loads(str(a['pins']))==pins,'source mismatch')
        startup(a,20,c['key'])
        report['cases'].append(dict(key=c['key'],sha256=fingerprint(folder/name),**compare(a,b)))
    return report


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    root=p.parse_args().root
    (root/'handover/yaw-preview.json').write_text(json.dumps(audit(root),indent=2,
                default=lambda v:v.item(),allow_nan=False)+'\n')
