"""Replay the deterministic 25/50 mm/s gait with four startup durations."""
import argparse
import copy
import csv
from hashlib import sha256
import json
from itertools import product
from pathlib import Path

import numpy as np
import torch

from go2_cts_actor import CTSActor
from go2_cts_gait_parameters import GaitActor, statistics
from go2_cts_ppo import Agent
from go2_cts_rollout import Plant, collect
from go2_cts_speed_specialist import ConditionalActor, restore


def verify_lead(path,agent,idle,mode,direction,table,extra_holdout,stop_gain,home_gain=None,capture_gain=None,start_ticks=None,gait_floor=None,capture_fr_flexion=None,fresh_holdout=False,lead_scale_min=0.,capture_fr_damping=None,lead_bias=(1.,1.),lead_start_bias=None):
    with path.open() as source:
        fit=[r for r in csv.DictReader(source) if float(r['speed'])==direction*.025]
    gains=sorted({float(r['lead_gain_per_m']) for r in fit})
    def rank(gain):
        rows=[r for r in fit if float(r['lead_gain_per_m'])==gain]
        return (sum(r['qualified']=='True' for r in rows),
                -max(abs(float(r['total_mm'])-150.) for r in rows))
    best=max(gains,key=rank)
    options=list(dict.fromkeys([0.,best]))
    angles=(-.085,-.035,.035,.085) if fresh_holdout else (-.075,-.025,.025,.075)
    conditions=list(product(angles,options))
    heading,gain=np.array(conditions*2).T
    params=np.repeat(table[[0,2]],len(conditions),axis=0)
    cases=[(mode,direction*.025,0.)]*len(conditions)
    seed=97 if fresh_holdout else 83
    plant=Plant(len(conditions),physics_seed=seed)
    plant.set_heading(heading)
    passed={}
    durations=(229,269,300,247,284) if extra_holdout else (229,269,300)
    if fresh_holdout:
        durations=(238,257,278,293)
    for motion in durations:
        if motion in (247,284):
            fresh=list(product((-.065,-.015,.015,.065),options))
            heading,gain=np.array(fresh*2).T
            plant.set_heading(heading)
        applied_gain=gain.copy()
        if home_gain is not None:
            applied_gain[(np.arange(len(gain))<len(conditions)) & (gain==best)]=home_gain
        if capture_gain is not None:
            applied_gain[(np.arange(len(gain))>=len(conditions)) & (gain==best)]=capture_gain
        swing_delta=None
        if capture_fr_flexion is not None:
            swing_delta=np.zeros((len(gain),4),dtype=np.float32)
            swing_delta[len(conditions):,1]=capture_fr_flexion
        damping=None
        if capture_fr_damping is not None:
            damping=np.where((np.arange(len(gain))>=len(conditions)) & (gain==best),capture_fr_damping,0.)
        data,_=collect(plant,agent,cases,motion,150,100,evaluation=True,travel_mode=mode,
                       lateral_feedback=direction,cross_track_gain=params[:,0],gait_parameters=params[:,1:],
                       idle_actor=idle,along_lead_gains=applied_gain,straight_gains=(0.,0.,stop_gain) if stop_gain else None,
                       lead_bias=np.repeat(lead_bias,len(conditions)),
                       lead_start_bias=np.repeat(lead_start_bias,len(conditions)) if lead_start_bias is not None else None,fr_landing_damping=damping,lead_scale_min=lead_scale_min,swing_flexion_delta=swing_delta,calibrated_start_ticks=start_ticks,lead_gait_floor=gait_floor,actor_probe_ticks=(0,1,63,motion-1,motion,motion+1,motion+149))
        label=f'verify-{motion}'
        np.savez_compressed(label+'.npz',**data,params=params,headings=heading,lead_gain_per_m=applied_gain)
        rows=statistics(data,direction)
        for i,row in enumerate(rows):
            row.update(pose='home' if i<len(conditions) else 'capture',yaw=heading[i],
                       target_mm=motion*.5,lead_gain_per_m=applied_gain[i])
        with Path(label+'.csv').open('x',newline='') as out:
            writer=csv.DictWriter(out,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
        passed[motion]=sum(r['qualified'] for i,r in enumerate(rows) if gain[i]==best)
    Path('selection.json').write_text(json.dumps(dict(gain=best,physics_seed=seed,lead_bias_home_capture=list(lead_bias),lead_start_bias_home_capture=lead_start_bias,capture_fr_damping=capture_fr_damping,lead_scale_min=lead_scale_min,home_gain=home_gain,capture_gain=capture_gain,start_ticks=start_ticks,gait_floor=gait_floor,capture_fr_flexion=capture_fr_flexion,gain_fit_csv=str(path.resolve()),
            fit_passes=rank(best)[0],gain_fit_cases=sum(float(r['lead_gain_per_m'])==best for r in fit),
            unique_cases_per_duration=8,independent_passes=passed),indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('base', type=Path)
    parser.add_argument('gait', type=Path)
    parser.add_argument('reference', type=Path, help='Original deterministic gen-8.npz')
    parser.add_argument('--routed', type=Path, help='Conditional right 50 mm/s policy')
    parser.add_argument('--idle-actor',type=Path,help='Original CTS used for the reference warmup')
    parser.add_argument('--local-control', action='store_true',
                        help='Compare protected lanes to a fresh baseline on this device')
    parser.add_argument('--after-calibration', action='store_true',
                        help='Ramp the complete calibrated command supplied to the CTS prior')
    parser.add_argument('--lead-feedback',action='store_true',
                        help='Scale the calibrated command by the measured lead over target distance')
    parser.add_argument('--verify-lead',type=Path,help='Select the gain on a completed fit CSV and use disjoint headings')
    parser.add_argument('--extra-holdout',action='store_true',help='Include two further durations and four unseen headings')
    parser.add_argument('--fresh-holdout',action='store_true',help='Test a frozen candidate at four new durations, four new headings and seed 97')
    parser.add_argument('--capture-cadence',type=float,help='Evaluate one additional sampled cadence for the capture crawl only')
    parser.add_argument('--home-lead-gain',type=float,help='Override the selected gain for Home while retaining the zero-gain control')
    parser.add_argument('--capture-lead-gain',type=float,help='Override the selected gain for capture while retaining the zero-gain control')
    parser.add_argument('--capture-fr-flexion',type=float,help='Test additional front-right knee flexion during capture rightward swing')
    parser.add_argument('--lead-gait-floor',type=float,help='Minimum gait amplitude when forward progress exceeds the request')
    parser.add_argument('--lead-start-ticks',type=int,help='Ramp the lead-corrected crawl request at command onset')
    parser.add_argument('--crawl-stop-gain',type=float,default=0.,help='Hold the tested longitudinal brake law fixed during verification')
    parser.add_argument('--brake-position',action='store_true',
                        help='Compare longitudinal position feedback after the 25 mm/s stop command')
    parser.add_argument('--lead-scale-min',type=float,default=0.,help='Lower bound for the calibrated crawl request scale')
    parser.add_argument('--capture-fr-damping',type=float,help='Extra front-right calf damping during late swing in capture backward crawl (N m s/rad)')
    parser.add_argument('--lead-bias-fit',type=Path,help='Use per-posture forward crawl feedforward measured in a completed training replay')
    args = parser.parse_args()
    if not -1<=args.lead_scale_min<=0 or args.lead_scale_min and not args.verify_lead:
        parser.error('Signed scale requires lead verification and a lower bound in [-1,0]')
    if sum((args.lead_feedback,args.after_calibration,args.brake_position))>1:
        parser.error('Choose one feedback or ramp experiment')
    if args.verify_lead and not (args.lead_feedback and args.idle_actor):
        parser.error('Independent lead validation requires lead feedback and the original idle actor')
    if args.extra_holdout and not args.verify_lead:
        parser.error('Extra holdout requires a lead verification')
    if args.fresh_holdout and (args.extra_holdout or not args.verify_lead):
        parser.error('Use the fresh heading and duration set with lead verification alone')
    if args.capture_cadence is not None and not args.verify_lead:
        parser.error('Capture cadence comparison requires lead verification')
    for gain in (args.home_lead_gain,args.capture_lead_gain):
        if gain is not None and (not args.verify_lead or not np.isfinite(gain) or gain<=0):
            parser.error('Posture-specific gain requires lead verification and a positive finite value')
    if args.lead_gait_floor is not None and (not args.verify_lead or not 0<=args.lead_gait_floor<=1):
        parser.error('Gait amplitude feedback requires lead verification and a floor in [0,1]')
    if args.lead_start_ticks is not None and (not args.verify_lead or args.lead_start_ticks<=0):
        parser.error('Combined startup ramp requires lead verification and positive ticks')
    cfg = json.loads(Path(__file__).with_name('go2_cts_pilot.json').read_text())
    agent = Agent(cfg)
    base, metadata = restore(args.base, cfg)
    direction = metadata['direction']
    mode = metadata.get('travel_mode',1)
    bias=(1.,1.)
    start_bias=None
    if args.lead_bias_fit is not None:
        fit=json.loads(args.lead_bias_fit.read_text())
        if mode!=0 or direction!=1 or not args.verify_lead or fit['gait_sha256']!=sha256(args.gait.read_bytes()).hexdigest():
            parser.error('Feedforward calibration requires its exact forward crawl checkpoint')
        with args.verify_lead.open() as source:
            available={float(r['lead_gain_per_m']) for r in csv.DictReader(source)}
        if fit['lower_bound']!=args.lead_scale_min or fit['gain'] not in available:
            parser.error('Feedforward calibration and lead feedback settings differ')
        start_bias=fit.get('lead_start_bias_home_capture')
        if start_bias is not None and (len(start_bias)!=2 or not all(args.lead_scale_min<=v<=1. for v in start_bias)):
            parser.error('Invalid startup feedforward calibration')
        bias=tuple(fit['lead_bias_home_capture'])
        if len(bias)!=2 or not np.isfinite(bias).all() or not all(args.lead_scale_min<=v<=1. for v in bias):
            parser.error('Invalid feedforward calibration')
    if args.capture_fr_damping is not None and (mode!=0 or direction!=-1 or not args.verify_lead
                                                  or not np.isfinite(args.capture_fr_damping) or args.capture_fr_damping<=0):
        parser.error('Landing damping requires backward crawl verification and a positive finite coefficient')
    if args.capture_fr_flexion is not None and (mode!=1 or direction!=-1 or not args.verify_lead):
        parser.error('Front-right swing comparison requires a rightward lead verification')
    if args.crawl_stop_gain and (mode!=0 or not args.verify_lead or args.crawl_stop_gain<0):
        parser.error('Crawl stop gain requires longitudinal lead verification and nonnegative gain')
    if mode==0 and not (args.lead_feedback or args.brake_position):
        parser.error('Longitudinal calibration requires lead or brake feedback')
    if args.brake_position and mode!=0:
        parser.error('Brake position comparison requires a longitudinal policy')
    base.swing_rad = 0.
    if args.routed:
        route = torch.load(args.routed, map_location='cpu', weights_only=False)
        if route['speed'] != direction*.05:
            raise ValueError('Wrong conditional speed')
        base = ConditionalActor(base, copy.deepcopy(base), route['speed'])
        base.load_state_dict({k[6:]: v for k,v in route['model'].items() if k.startswith('actor.')})
    agent.actor = GaitActor(base, args.routed is not None,mode)
    selection = torch.load(args.gait, map_location='cpu', weights_only=False)
    assert selection.get('travel_mode',1)==mode and selection.get('direction',direction)==direction
    idle=None
    if args.idle_actor:
        idle=CTSActor().eval()
        idle.load_state_dict(torch.load(args.idle_actor,map_location='cpu')['actor'])
    actions = selection['logits'].argmax(-1).numpy()
    table=np.column_stack([np.take(levels,actions[:,i]) for i,levels in enumerate(selection['levels'])])
    if args.verify_lead:
        with np.load(args.reference) as original:
            np.testing.assert_array_equal(table,original['params'][::12])
        if args.capture_cadence is not None:
            if args.capture_cadence not in selection['levels'][3]:
                parser.error('Capture cadence must be in the trained categorical action space')
            table[2,3]=args.capture_cadence
        verify_lead(args.verify_lead,agent,idle,mode,direction,table,args.extra_holdout,args.crawl_stop_gain,
                    args.home_lead_gain,args.capture_lead_gain,args.lead_start_ticks,args.lead_gait_floor,args.capture_fr_flexion,args.fresh_holdout,args.lead_scale_min,args.capture_fr_damping,bias,start_bias)
        return
    contexts = np.repeat(np.arange(4), 12)
    parameters = table[contexts]
    settings = (0.,8.,16.,32.) if args.lead_feedback else (0,25,50,100)
    if args.brake_position:
        settings=(0.,1.,3.,5.)
    protected_speed=.05 if mode==1 else .08
    conditions = list(product((direction*.025, direction*protected_speed), settings, (0., .05, -.05)))
    speed, ramp, heading = np.array(conditions * 2).T
    plant = Plant(len(conditions))
    plant.set_heading(heading)
    cases = [(mode, v, 0.) for v, _, _ in conditions]
    kwargs = dict(evaluation=True, lateral_feedback=direction, cross_track_gain=parameters[:,0],
                  gait_parameters=parameters[:,1:],travel_mode=mode,idle_actor=idle)
    protected = (abs(speed) == protected_speed) | (ramp == 0)
    with np.load(args.reference) as original:
        np.testing.assert_array_equal(parameters, original['params'])
        np.testing.assert_array_equal(heading, original['headings'])
        if args.local_control:
            control, _ = collect(plant, agent, cases, 300, 150, 100, **kwargs)
            np.savez_compressed('control.npz', **control)
        else:
            control = original
        setting = 'calibrated_start_ticks' if args.after_calibration else 'lateral_start_ticks'
        if args.lead_feedback:
            setting = 'along_lead_gains'
        extra={setting:ramp}
        if args.brake_position:
            gain=np.where(abs(speed)==.025,ramp,0.)
            extra=dict(straight_gains=(0.,0.,gain))
        data, _ = collect(plant, agent, cases, 300, 150, 100, **extra, **kwargs)
        label = 'lead' if args.lead_feedback else 'ramp'
        field = 'lead_gain_per_m' if args.lead_feedback else 'ramp_ticks'
        if args.brake_position:
            label,field='brake','brake_gain_s_inv'
            for key,steps in [('state',301),('feet',600),('loads',600)]:
                np.testing.assert_array_equal(data[key][:steps],control[key][:steps])
        np.savez_compressed(label+'.npz', **data, params=parameters, headings=heading,
                            **{field:gain if args.brake_position else ramp})
        for key in ('state', 'feet', 'loads'):
            np.testing.assert_array_equal(data[key][:, protected], control[key][:, protected])
    rows = statistics(data, direction)
    for i, row in enumerate(rows):
        row.update(pose='home' if i < len(conditions) else 'capture',
                   yaw=heading[i],
                   first_three_mm=row['total_mm']-row['late_mm'])
        if args.brake_position:
            row[field]=gain[i]
        elif args.lead_feedback:
            row['lead_gain_per_m']=ramp[i]
        else:
            row['ramp_s']=.02*ramp[i]
    with Path(label+'.csv').open('x', newline='') as out:
        writer = csv.DictWriter(out, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == '__main__':
    main()
