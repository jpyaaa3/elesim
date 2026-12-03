"""Export a fixed-speed gait candidate with its measured-roll gait table."""
import argparse
import copy
import json
from pathlib import Path

import numpy as np
import torch

from go2_cts_gait_parameters import GaitActor
from go2_cts_speed_specialist import ConditionalActor, restore


class FixedSpeedGait(torch.nn.Module):
    """Inputs are CTS history, task6, arm roll at onset, and seconds since onset (-1 to brake)."""
    def __init__(self, actor, params, speed):
        super().__init__()
        self.actor = actor
        self.register_buffer('params', torch.as_tensor(params, dtype=torch.float64))
        self.speed = speed

    def forward(self, history, task, onset_roll, elapsed, command_scales=None):
        table = self.params[(onset_roll.flatten() < -.75).long()]
        phase = elapsed.double()*table[:,3:4]*(2*np.pi)
        moving = (elapsed >= 0).to(history.dtype)
        clock = torch.cat((phase.sin(), phase.cos(), table[:,1:3]), dim=1).to(history.dtype)
        speed = torch.full_like(task[:,:1], self.speed)
        context=torch.cat((task, moving*clock, speed), dim=1)
        if command_scales is not None:
            context=torch.cat((context,command_scales),dim=1)
        return self.actor(history,context)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('base', type=Path)
    parser.add_argument('selection', type=Path)
    parser.add_argument('evaluation', type=Path)
    parser.add_argument('examples', type=Path)
    parser.add_argument('--routed', type=Path)
    parser.add_argument('--crawl-lead-gain',type=float,help='Export the signed 25 mm/s candidate and five-frame scale input')
    parser.add_argument('--capture-lead-gain',type=float,help='Use the separately verified gain at capture arm roll')
    args = parser.parse_args()
    torch.set_num_threads(1)
    cfg = json.loads(Path(__file__).with_name('go2_cts_pilot.json').read_text())
    base, metadata = restore(args.base, cfg)
    base.swing_rad = 0.
    mode=metadata.get('travel_mode',1)
    crawl=args.crawl_lead_gain is not None
    if args.capture_lead_gain is not None and (not crawl or not np.isfinite(args.capture_lead_gain) or args.capture_lead_gain<=0):
        parser.error('Capture lead gain requires a crawl export and a positive finite value')
    gains=(args.crawl_lead_gain,args.capture_lead_gain if args.capture_lead_gain is not None else args.crawl_lead_gain)
    speed = metadata['direction']*(.025 if crawl else .05 if mode==1 else .08)
    if args.routed:
        saved = torch.load(args.routed, map_location='cpu', weights_only=False)
        assert saved['speed'] == metadata['direction']*.05
        base = ConditionalActor(base, copy.deepcopy(base), saved['speed'])
        base.load_state_dict({k[6:]:v for k,v in saved['model'].items() if k.startswith('actor.')})
    selection = torch.load(args.selection, map_location='cpu', weights_only=False)
    assert selection.get('travel_mode',1)==mode and selection.get('direction',metadata['direction'])==metadata['direction']
    actions = selection['logits'][[0,2] if crawl else [1,3]].argmax(-1).numpy()
    params = np.column_stack([np.take(levels, actions[:,i]) for i,levels in enumerate(selection['levels'])])
    with np.load(args.evaluation) as reference:
        if crawl:
            assert args.crawl_lead_gain>0 and args.crawl_lead_gain in reference['lead_gain_per_m']
        for i, group in enumerate(np.array_split(np.flatnonzero(reference['cases'][:,1]==speed),2)):
            assert len(group) and (reference['cases'][group,0]==mode).all()
            if crawl:
                assert gains[i] in reference['lead_gain_per_m'][group]
            np.testing.assert_array_equal(reference['params'][group],np.broadcast_to(params[i],(len(group),4)))
    actor = GaitActor(base.eval(), args.routed is not None,mode)
    # The routed right policy selects the same expert throughout this command and its stop.
    fixed = GaitActor((base.base if crawl else base.expert).eval(),False,mode) if args.routed else actor
    model = FixedSpeedGait(fixed, params, speed).eval()
    with np.load(args.examples) as ex:
        histories = torch.from_numpy(ex['history'].reshape(-1,5,45)).float()
    task = torch.zeros(1,6)
    task[0,mode]=1.
    with torch.inference_mode():
        args0 = (histories[:1], task, torch.zeros(1,1), torch.zeros(1,1))
        if crawl:
            args0+=(torch.ones(1,5),)
        traced = torch.jit.trace(model, args0)
        traced.save('actor.pt')
        loaded = torch.jit.load('actor.pt')
        max_error = 0.
        for history in histories.split(1):
            for row,roll in enumerate((0.,-1.53)):
                _,knee,hip,freq = params[row]
                for tick in (0,31,217,299,-1):
                    seconds = tick*.02 if tick>=0 else -1.
                    phase = 2*np.pi*seconds*freq
                    gait = [np.sin(phase),np.cos(phase),knee,hip] if tick>=0 else [0.]*4
                    context=torch.cat((task,task.new_tensor([[*gait,speed]])),1)
                    inputs=(history,task,task.new_tensor([[roll]]),torch.tensor([[seconds]],dtype=torch.float64))
                    if crawl:
                        scale=torch.linspace(0.,1.,5).roll(tick%5).reshape(1,5)
                        context=torch.cat((context,scale),dim=1)
                        inputs+=(scale,)
                    expected = actor(history,context)
                    result = loaded(*inputs)
                    torch.testing.assert_close(result, expected, rtol=0., atol=1e-6)
                    max_error = max(max_error,float((result-expected).abs().max()))
    extra=dict(lead_gain_per_m=args.crawl_lead_gain,scale_history='Five chronological float32 factors: clip(1-gain*(signed_travel_m-abs(speed)*elapsed_s),0,1); append 1 outside motion.') if crawl else {}
    minimum=selection.get('identity',{}).get('lead_scale_min',0.)
    if crawl and minimum:
        if not -1.<=minimum<=0.:
            raise ValueError('Unsupported lower bound for the crawl command scale')
        verification=json.loads(args.evaluation.with_name('selection.json').read_text())
        if verification.get('lead_scale_min')!=minimum:
            raise ValueError('Crawl verification uses a different feedback scale')
        bias=verification.get('lead_bias_home_capture',[1.,1.])
        startup=verification.get('lead_start_bias_home_capture')
        extra.update(lead_scale_min=minimum,lead_bias_home_capture=bias,
                     scale_history='Append 1 outside motion. During motion append clip(bias-gain*(signed_travel_m-abs(speed)*elapsed_s),lead_scale_min,1) to five chronological float32 scales.')
        if startup is not None:
            extra.update(lead_start_bias_home_capture=startup,lead_bias_ramp_ticks=50)
    if args.capture_lead_gain is not None:
        extra['lead_gain_home_capture']=list(gains)
    with np.load(args.evaluation) as ref, torch.inference_mode():
        if crawl and 'probe_ticks' in ref:
            ticks=ref['probe_ticks']
            motion=int(ref['motion'])
            posture_gains=np.repeat(gains,len(ref['cases'])//2)
            selected=np.flatnonzero((ref['cases'][:,1]==speed)&(ref['lead_gain_per_m']==posture_gains))
            assert len(selected) and np.any(ticks>=motion) and np.any((ticks>0)&(ticks<motion))
            probe_histories,tasks,means=(ref[key] for key in ('probe_history','probe_task','probe_mean'))
            # Reconstruct what the caller must supply, independent of the saved actor inputs.
            state=ref['state'].astype(np.float32)
            w,x,y,z=state[0,:,3:7].T
            heading=np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z))
            c,s=np.cos(heading),np.sin(heading)
            delta=state[:motion,:,:2]-state[0,:,:2]
            along=c*delta[:,:,0]+s*delta[:,:,1] if mode==0 else c*delta[:,:,1]-s*delta[:,:,0]
            times=np.arange(motion)[:,None]
            bias=np.repeat(extra.get('lead_bias_home_capture',[1.,1.]),len(posture_gains)//2)
            startup=(np.repeat(extra['lead_start_bias_home_capture'],len(posture_gains)//2)
                     if 'lead_start_bias_home_capture' in extra else bias)
            baseline=bias+np.maximum(0.,1.-times/50.)*(startup-bias)
            expected_scales=np.clip(baseline-posture_gains*(np.sign(speed)*along-times*.02*abs(speed)),minimum,1.)
            scale_error=0.
            for i,tick in enumerate(ticks):
                for frame,historical in enumerate(range(tick-4,tick+1)):
                    expectation=expected_scales[historical,selected] if 0<=historical<motion else 1.
                    error=np.max(abs(tasks[i,selected,11+frame]-expectation))
                    scale_error=max(scale_error,float(error))
            if scale_error>2e-6:
                raise ValueError(f'Exported feedback contract disagrees with real input history by {scale_error}')
            extra['rollout_max_scale_error']=scale_error
            count=0
            observed_error=0.
            for step,tick in enumerate(ticks):
                for lane in selected:
                    task=torch.from_numpy(tasks[step,lane:lane+1])
                    roll=0. if lane<len(ref['cases'])//2 else -1.53
                    result=loaded(torch.from_numpy(probe_histories[step,lane:lane+1]),task[:,:6],
                                  task.new_tensor([[roll]]),torch.tensor([[tick*.02 if tick<motion else -1.]],dtype=torch.float64),
                                  task[:,11:16])
                    expected=torch.from_numpy(means[step,lane:lane+1])
                    torch.testing.assert_close(result,expected,rtol=0.,atol=1e-6)
                    observed_error=max(observed_error,float((result-expected).abs().max()))
                    count+=1
            extra.update(rollout_inputs=count,rollout_max_action_error=observed_error)
    if crawl and selection.get('identity',{}).get('crawl_stop_gain',0.):
        extra['longitudinal_stop_gain']=selection['identity']['crawl_stop_gain']
    Path('contract.json').write_text(json.dumps(dict(speed_m_s=speed, arm_roll_split_rad=-.75,**extra,
        axis='y' if mode==1 else 'x',params_home_capture=params.tolist(),
        columns=['cross_feedback_s_inv','knee_rad','hip_rad' if mode==1 else 'thigh_rad','frequency_hz'],
        tracking_gain=metadata['feedback_gain'], requires_cross_track_velocity_damping=.3,
        max_action_error=max_error, verified_inputs=len(histories)*10),indent=2)+'\n')


if __name__ == '__main__':
    main()
