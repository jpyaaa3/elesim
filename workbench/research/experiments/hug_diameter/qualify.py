"""Fresh physical qualification of an exported field actor and aligned paths."""
from argparse import ArgumentParser
from pathlib import Path
import json
import numpy as np

from ..hug_pipeline.contracts import load_study, canonical, save, sha
from ..hug_pipeline.evaluation import align, check_commands
from .blend import validate, TICKS
from .field import Field
from .library import read
from .reuse import write_batch


def verify_metadata(study,case,actor):
    from ..hug_c.control import action_rates
    m=actor.metadata
    if (m['case']!=case or m['scripted_prefix'] is not False or m['updates']<=0
            or m['simulation_context']!=dict(study['shared_context'],case_sha256=canonical(case))
            or not np.allclose(actor.rate,action_rates(study['settings']),rtol=0,atol=1e-12)
            or m['records'][-1]['bins']!=[-1] or m['records'][-1]['fraction']<.7):
        raise ValueError('Actor and training evidence differ')
    if set(i for r in m['records'] for i in r['bins']) != set(range(-1,32)):
        raise ValueError('Missing reverse states')


def evaluate(root,slot,policy,dst):
    """Three clean Home replicas without loading any teacher or reset state."""
    import torch
    from ..hug_pipeline.task import LinearHugEnv
    from ..hug_c.experiment import check_versions
    from ..hug_pipeline.linear import at_target
    check_versions()
    study=load_study(root)
    case=read(root/'selection.json')['cases'][slot]
    actor=Field.load(policy)
    verify_metadata(study,case,actor)
    dst.mkdir(parents=True,exist_ok=False)
    exp=dict(settings=study['settings'],simulation_context=actor.metadata['simulation_context'],cases=[case])
    env=LinearHugEnv(exp,case,dst/'assets',n_envs=3,backend=study['backend'],auto_reset=False,video=False)
    s=study['settings']
    obs,_=env.reset()
    batch=[]
    def record(core):
        both=(core.last_touch>0).all(-1)
        clear=(core.object_clearance()>=s['lift_clearance_m'])&~core.last_floor
        batch.append(torch.cat((core.mapper.waypoint,core.actual(),
            torch.stack((both,clear,core.fault,core.last_wrong_face,core.grasp_tick>=0,
                         core.success,core.hold.count,core.hold.fraction(),core.hold.maximum_slip,
                         core.linear_budget.spent),1)),1))
    record(env)
    env.tick_monitor=record
    observations,actions=[],[]
    done_at=np.zeros(3,dtype=int)
    with torch.no_grad():
        for _ in range(env.max_episode_length):
            o=obs['policy'].detach().cpu().numpy().copy()
            a=actor(o).astype('float32')
            observations.append(o)
            actions.append(a)
            obs,_,done,_=env.step(torch.as_tensor(a,device=env.device))
            done_at[(done_at==0)&done.cpu().numpy()]=len(batch)-1
            if np.all(done_at):break
    records=torch.stack(batch).detach().cpu().numpy()
    results=[]
    for i,last in enumerate(done_at):
        if last<=0:raise RuntimeError('Missing terminal verdict')
        trace=records[:last+1,i,:]
        both,clear,bad,wrong,grasp,passed,hold,contact,slip,travel=trace[:,8:].T
        ticks=lambda v: int(np.argmax(v)) if np.any(v) else None
        final=bool(at_target(trace[-1,4],trace[-1,0]))
        ok=bool(passed[-1] and final and not bad.any() and not wrong.any()
                and hold[-1]>=500 and contact[-1]>=s['hold_contact_fraction'] and slip[-1]<=s['hold_slip_m'])
        events=[0,ticks(grasp),ticks(clear),int(last-hold[-1]+1),int(last)] if ok else []
        row=dict(case_id=case['case_id'],replica=i+1,accepted=ok,events=events,first_both_tick=ticks(both),
                 wrong=ticks(wrong),fault=ticks(bad),hold_ticks=int(hold[-1]),contact_fraction=float(contact[-1]),
                 slip_mm=1000*float(slip[-1]),spent_linear_deg=float(travel[-1]),at_target=final,
                 scripted_prefix=False)
        results.append(row)
        np.savez_compressed(dst/f'rollout-{i+1}.npz',commands=trace[:,:4],actual=trace[:,4:8],status=trace[:,8:],
                            observations=np.array(observations)[:last//10,i],actions=np.array(actions)[:last//10,i],
                            events=np.asarray(events,dtype=int))
    report=dict(accepted=all(r['accepted'] for r in results),results=results,policy_sha256=sha(policy),
                case=case,nominal_home=True,scripted_prefix=False,replicas=3,
                outputs={f.name:sha(f) for f in dst.glob('rollout-*.npz')})
    save(dst/'report.json',report)
    print(json.dumps(results[0]))
    if not report['accepted']:raise RuntimeError('Failed independent nominal Home gate')


def padded(c):
    return validate(np.pad(c,((0,len(TICKS)-len(c)),(0,0)),mode='edge'))


def package(root, dirs, output):
    """Only verified Home rollouts may enter alignment. Replay both raw and aligned."""
    study=read(root/'plan.json')
    cases=read(root/'selection.json')['cases'][:3]
    originals=[]
    provenance=[]
    for case,d in zip(cases,dirs,strict=True):
        outcome=read(d/'report.json')
        if (outcome['case']!=case or not outcome['accepted'] or len(outcome['results'])!=3
                or any(not r['accepted'] or r['scripted_prefix'] for r in outcome['results'])):
            raise ValueError('Failed nominal actor')
        paths=[]
        for rep in range(1,4):
            f=d/f'rollout-{rep}.npz'
            if outcome['outputs'][f.name]!=sha(f):
                raise ValueError('Modified verified rollout')
            with np.load(f,allow_pickle=False) as z:
                paths.append(dict(commands=check_commands(z['commands'],study),events=z['events']))
        originals.append(paths[0])
        provenance.append(dict(policy=outcome['policy_sha256'],rollouts=outcome['outputs'],
                            repeats_identical=all(np.array_equal(p['commands'],paths[0]['commands']) for p in paths)))
    aligned,events=align(originals,study)
    rows,cmds=[],[]
    for method,seq in (('unaligned',[p['commands'] for p in originals]),('anchor',aligned)):
        for i,(case,path) in enumerate(zip(cases,seq,strict=True)):
            for k in range(3):
                rows.append(dict(case,method=method,rank=k,point=i+1,lane=len(cmds),split='train'))
                cmds.append(padded(path))
    write_batch(output,'qualification',study['diameter_mm'],rows,cmds,provenance=provenance,events=events)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest='action',required=True)
    a=sub.add_parser('actor')
    a.add_argument('root',type=Path)
    a.add_argument('slot',type=int,choices=(0,1,2))
    a.add_argument('policy',type=Path)
    a.add_argument('output',type=Path)
    a=sub.add_parser('paths')
    a.add_argument('root',type=Path)
    a.add_argument('reports',nargs=3,type=Path)
    a.add_argument('output',type=Path)
    args=p.parse_args()
    if args.action=='actor':evaluate(args.root,args.slot,args.policy,args.output)
    else:package(args.root,args.reports,args.output)
