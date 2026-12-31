"""Replay a packaged left-trained diagonal brake in all four directions."""
import argparse
from pathlib import Path

import numpy as np
import torch

import go2_diagonal_impulse as imp
from go2_diagonal_feedback_ppo import Policy, Residual
from go2_diagonal_mirror import replay
from go2_diagonal_paired_receive import DirectionalBrake, FILTERS


def load_brake(path, reference, goals, *, adaptive_controller=None):
    """Use the same left-canonical controller for either lateral sign."""
    imp.KNOTS=imp.FINE_KNOTS
    policy=Policy()
    with np.load(path,allow_pickle=False) as z:
        version=str(z['format'])
        if version not in ('diagonal-paired-impact-v1','diagonal-directed-impact-v1','diagonal-adaptive-impact-v1'):
            raise ValueError('Unknown diagonal brake format')
        kinds=z['brake_kind'].tolist()
        cfg=z['brake_settings']
        if len(kinds)!=2 or any(k not in FILTERS for k in kinds) or cfg.shape!=(2,3) or not np.isfinite(cfg).all():
            raise ValueError('Expected two forward/backward filter configurations')
        selected=list(zip(kinds,cfg))
        policy.load_state_dict({k:torch.from_numpy(z['ppo.'+k]) for k in policy.state_dict()})
        primary={k:z['left.'+k] for k in ('centers','coefficients','geometry','support_radius')}
        n=len(goals)
        res=Residual(n,primary,policy,0,0.,impact=True)
        if version=='diagonal-paired-impact-v1':
            return DirectionalBrake(reference,res,selected)
        from go2_diagonal_pad_impulse_fit import PadPulse
        forward=np.asarray(goals)[:,0]>0.
        if version=='diagonal-adaptive-impact-v1':
            d=(~forward).astype(int)
            if 'continuation' in z:
                res.continuation=z['continuation'][d]
            condition=(z['pulse_gain'][d],z['pulse_center'],z['pulse_axis'])
            controller=PadPulse if adaptive_controller is None else adaptive_controller
            if 'clock_tree' in z:
                from go2_diagonal_clock_choice import SelectPulse,configure
                study=SelectPulse(reference,res,selected,None,z['pulse'][d],condition=condition)
                configure(study,z['clock_alternate'],tree=z['clock_tree'],margin=float(z['clock_margin']))
                return study
            study = controller(reference,res,selected,None,z['pulse'][d],condition=condition)
            if 'clock_weight' in z:
                weight = float(z['clock_weight'])
                if not 0. <= weight <= 1. or z['clock_alternate'].shape != (8,):
                    raise ValueError('Expected a clock mixture in [0,1] and eight alternate force coefficients')
                study.clock_mix = forward * weight
                study.alternate_force = z['clock_alternate']
                if bool(z['clock_predict_slip']):
                    study.approach_only = np.full(n,bool(z['clock_approach']))
                    study.slip_anchor = np.zeros((n,4,2))
                    study.slip_contact = np.zeros((n,4),bool)
            return study
        forward_policy=Policy()
        forward_policy.load_state_dict({k:torch.from_numpy(z['forward.'+k]) for k in forward_policy.state_dict()})
        res.reference_policy=forward_policy
        res.reference_lanes=forward
        terminal={k.removeprefix('terminal.'):z[k] for k in z.files if k.startswith('terminal.')}
        pulse=np.where(forward[:,None],z['pulse'],0.)
        study=PadPulse(reference,res,selected,terminal or None,pulse)
        study.model_mask=forward
        return study


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('actor',type=Path,help='Original CTS diagonal walking actor')
    p.add_argument('reference',type=Path,help='Loaded Home Stand reference')
    p.add_argument('brake',type=Path,help='PPO actor, left brake tables, and forward/backward filter settings')
    p.add_argument('out',type=Path)
    p.add_argument('--encoder')
    p.add_argument('--video-start',type=int,choices=range(len(imp.STARTS)),default=4)
    a=p.parse_args()
    goals=np.tile([(vx,vy) for vx in (.8,-.8) for vy in (.35,-.35)],(len(imp.STARTS),1))
    replay(a.actor,a.out,imp.STARTS,a.encoder,load_brake(a.brake,a.reference,goals),a.video_start)


if __name__=='__main__':
    main()
