"""Compare PPO-to-MPC handoffs with identical physical movement and Pilot inputs."""
import argparse
import json
from pathlib import Path

import numpy as np


def outcome(trace, report, start):
    pilot=trace['source_line']>=0
    nonzero=np.any(trace['requested']!=0,axis=1)&pilot
    accepted=np.all(trace['requested']==trace['applied'],axis=1)&nonzero
    indices=np.flatnonzero(accepted)
    first=int(indices[0]) if len(indices) else None
    end=first if first is not None else len(pilot)-1
    center=trace['state'][start:end+1,:2]
    return dict(passed=report['passed'],fault=report['fault'],fall=report['fall'],
                pilot_ticks=int(pilot.sum()),received_nonzero=int(nonzero.sum()),applied_nonzero=int(accepted.sum()),
                first_applied_delay_s=(first-start)*.02 if first is not None else None,
                max_displacement_before_application_mm=float(np.linalg.norm(center-center[0],axis=1).max()*1000),
                final_stage=report['final_stage'],final_speed_mm_s=1000*report['final_speed'])


def compare(previous,candidate):
    rows=[]
    for pose in ('home','capture'):
        for speed in (.08,-.08):
            stem=f'{pose}-{speed:+.2f}'
            old_report,new_report=(json.loads((p/(stem+'.json')).read_text()) for p in (previous,candidate))
            with np.load(previous/(stem+'.npz')) as a,np.load(candidate/(stem+'.npz')) as b:
                common=min(len(a['state']),len(b['state']))
                for field in ('source_line','requested'):
                    np.testing.assert_array_equal(a[field][:common],b[field][:common])
                start=int(np.flatnonzero(b['source_line']>=0)[0])
                np.testing.assert_array_equal(a['state'][:start+1],b['state'][:start+1])
                for key in ('owners','applied','stages'):
                    np.testing.assert_array_equal(a[key][:start],b[key][:start])
                assert old_report['ppo_along_mm']==new_report['ppo_along_mm']
                rows.append(dict(pose=pose,speed=speed,ppo_travel_mm=new_report['ppo_along_mm'],
                                 matched_state_ticks=start+1,previous=outcome(a,old_report,start),
                                 candidate=outcome(b,new_report,start)))
    return rows


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for arg in ('previous','candidate','output'):
        parser.add_argument(arg,type=Path)
    args=parser.parse_args()
    args.output.write_text(json.dumps(compare(args.previous,args.candidate),indent=2)+'\n')
