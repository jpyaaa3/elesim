"""Export the exact intermediate-speed checkpoints evaluated in a stage manifest."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from go2_cts_speed_specialist import restore


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stages',type=Path)
    parser.add_argument('examples',type=Path)
    args=parser.parse_args()
    cfg=json.loads(Path(__file__).with_name('go2_cts_pilot.json').read_text())
    stages=json.loads(args.stages.read_text())
    with np.load(args.examples) as data:
        frames=torch.from_numpy(data['history'].reshape(-1,5,45)).float()
    torch.set_num_threads(1)
    parity={}
    with torch.inference_mode():
        for name,stage in stages.items():
            if not name.endswith('-medium'):
                continue
            path=Path(stage['checkpoint'])
            actor,metadata=restore(path,cfg)
            actor.eval()
            task=torch.zeros(1,6)
            axis=metadata.get('travel_mode',1)
            task[0,axis]=1.
            export=Path(stage['export'])
            torch.jit.trace(actor,(frames[:1],task)).save(str(export))
            reloaded=torch.jit.load(str(export)).eval()
            maximum=0.
            count=0
            for frame in frames.split(1):
                for speed in [0.,*stage['speeds']]:
                    observation=frame.clone()
                    observation[:,-1,6+axis]=speed*2
                    for error in (-.04,0.,.04):
                        task[0,5]=error
                        delta=float((actor(observation,task)-reloaded(observation,task)).abs().max())
                        maximum=max(maximum,delta)
                        assert delta<=1.e-6
                        count+=1
            parity[name]=dict(inputs=count,max_action_error=maximum,
                              checkpoint_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                              actor_sha256=hashlib.sha256(export.read_bytes()).hexdigest())
    assert parity
    (args.stages.parent/'medium-export-parity.json').write_text(json.dumps(parity,indent=2)+'\n')


if __name__=='__main__':
    main()
