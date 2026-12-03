"""Fit the forward CTS contact-aligned reference to the mirrored joint basis."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from go2_cts_actor import CTSActor
from go2_cts_backward_loop import RecordingPlant
from go2_cts_forward_rhythm import ForwardRhythmActor
from go2_cts_half_stride_ppo import prepare
from go2_cts_rollout import collect


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('checkpoint',type=Path)
    cli.add_argument('out',type=Path)
    args=cli.parse_args()
    ck=torch.load(args.checkpoint,map_location='cpu',weights_only=False)
    actor=ForwardRhythmActor(CTSActor())
    actor.load_state_dict({k[6:]:v for k,v in ck['model'].items() if k.startswith('actor.')})
    actor.eval()
    plant=RecordingPlant(2,physics_seed=97)
    plant.actions=[]
    plant.set_heading(np.tile([-.06,.06],2))
    warm=ck['identity']['config']['warmup_ticks']
    with torch.no_grad():
        data,_=collect(plant,argparse.Namespace(actor=actor),[(0,.8,0.)]*2,600,0,warm,evaluation=True,
                       travel_mode=0,straight_gains=(2.,.6),cross_track_gain=3.,
                       forward_rhythm=True,idle_actor=actor.base)
    coeff,_=prepare(dict(loads=data['loads'],actions=torch.stack(plant.actions).numpy(),warmup=warm))
    args.out.write_text(json.dumps(coeff.tolist()))


if __name__=='__main__':
    main()
