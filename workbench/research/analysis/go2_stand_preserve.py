"""Keep physically verified motor-state entries when updating a Stand profile."""
import argparse
import csv
from pathlib import Path

import numpy as np


def verified_profile(directory,tag):
    with np.load(directory/f'{tag}-f.npz') as archive:
        profile=dict(archive)
    keys=[];passed=[]
    for group in ('forward','middle'):
        with (directory/f'{group}-{tag}'/'scores.csv').open() as stream:
            for row in csv.DictReader(stream):
                keys.append((group,row['source'],row['idle_tick'],row['phase'],row.get('idle_offset_seconds','')))
                passed.append(row['stand_and_brake_pass']=='True')
    if len(keys)!=len(profile['signatures']) or len(set(keys))!=len(keys):
        raise ValueError('Replay must cover every entry in the same forward brake bank')
    return profile,keys,np.asarray(passed)


def promote_feedback(gains,width):
    if gains.shape[1]==30 and width>=33:
        gains=np.column_stack((gains,np.broadcast_to([0.,.045,0.],(len(gains),3))))
    if gains.shape[1]==33 and width==34:
        gains=np.pad(gains,((0,0),(0,1)))
    if gains.shape[1]!=width:raise ValueError('Incompatible feedback channels')
    return gains


def preserve(directory,newer,previous,out):
    profile,keys,passed=verified_profile(directory,newer)
    for tag in previous:
        old,old_keys,old_pass=verified_profile(directory,tag)
        if keys!=old_keys:raise ValueError('Forward brake conditions differ')
        for field in ('signatures','lead_records','start','blend','hold_age','direction','lead_begin'):
            np.testing.assert_array_equal(profile[field],old[field])
        coeff=old['coeff']
        if bool(profile.get('settle',False)) and not bool(old.get('settle',False)):
            coeff=np.concatenate((coeff,np.zeros_like(coeff[:,:2])),axis=1)
        width=max(profile['feedback'].shape[1],old['feedback'].shape[1])
        profile['feedback']=promote_feedback(profile['feedback'],width)
        feedback=promote_feedback(old['feedback'],width)
        if coeff.shape!=profile['coeff'].shape:
            raise ValueError('Incompatible control parameterization')
        use=old_pass&~passed
        profile['coeff'][use]=coeff[use]
        profile['feedback'][use]=feedback[use]
        passed|=use
    # Fit predictions belong to the source snapshots. This merged profile
    # has to be replayed from walking before it can claim any actual passes.
    np.savez_compressed(out,**{k:v for k,v in profile.items() if not k.startswith('fit_')})
    print(f'{passed.sum()}/{len(passed)} previously verified entries represented; full replay required')


def replace_subset(base,subset,out):
    with np.load(base) as archive:profile=dict(archive)
    with np.load(subset) as archive:update=dict(archive)
    idx=update['condition_indices']
    if idx.ndim!=1 or len(idx)!=len(set(idx)) or idx.min()<0 or idx.max()>=len(profile['signatures']):
        raise ValueError('Invalid subset indices')
    for field in ('start','blend','hold_age','direction','lead_begin','settle'):
        np.testing.assert_equal(profile.get(field),update.get(field))
    for field in ('signatures','lead_records'):
        np.testing.assert_array_equal(profile[field][idx],update[field])
    width=max(profile['feedback'].shape[1],update['feedback'].shape[1])
    for record in (profile,update):record['feedback']=promote_feedback(record['feedback'],width)
    for field in ('coeff','feedback'):
        profile[field][idx]=update[field]
    for key in ('fit_slip_m','fit_net_deg','fit_cycle_mean_deg'):
        if key in update:
            values=profile.get(key,np.full(len(profile['signatures']),np.nan)).copy()
            values[idx]=update[key]
            profile[key]=values
    np.savez_compressed(out,**profile)


def propose(directory,base,previous,subsets,out):
    """Keep actual passes; on unresolved entries compare measured shooting predictions."""
    preserve(directory,base,previous,out)
    with np.load(out) as archive:profile=dict(archive)
    _,keys,passed=verified_profile(directory,base)
    for tag in previous:
        _,other,old_pass=verified_profile(directory,tag)
        if keys!=other:raise ValueError('Forward brake conditions differ')
        passed|=old_pass
    # Permit a new branch on each unresolved entry. Official acceptance is
    # always decided by a separate full walking replay of the combined bank.
    best=np.full(len(keys),np.inf)
    for path in subsets:
        with np.load(path) as archive:update=dict(archive)
        idx=update['condition_indices']
        for field in ('signatures','lead_records'):
            np.testing.assert_array_equal(profile[field][idx],update[field])
        for field in ('start','blend','hold_age','direction','lead_begin','settle'):
            np.testing.assert_equal(profile.get(field),update.get(field))
        ratios=np.column_stack((update['fit_slip_m']/.01,update['fit_net_deg']/.25,update['fit_cycle_mean_deg']/.5))
        penalty=np.maximum(ratios-1.,0.)
        score=penalty.max(1)+.4*penalty.sum(1)+.001*ratios.mean(1)
        if 'fit_pass' in update:score+=np.where(update['fit_pass'],-1.,.01)
        keep=(~passed[idx])&(score<best[idx])
        where=idx[keep]
        width=max(profile['feedback'].shape[1],update['feedback'].shape[1])
        for record in (profile,update):record['feedback']=promote_feedback(record['feedback'],width)
        for field in ('feedback','coeff'):profile[field][where]=update[field][keep]
        best[where]=score[keep]
    np.savez_compressed(out,**profile)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    commands=cli.add_subparsers(dest='action',required=True)
    keep=commands.add_parser('preserve',help='Retain verified entries from earlier full replays')
    keep.add_argument('directory',type=Path)
    keep.add_argument('newer')
    keep.add_argument('out',type=Path)
    keep.add_argument('previous',nargs='+')
    subset=commands.add_parser('subset',help='Install refitted entries in their original profile')
    for name in ('base','subset','out'):subset.add_argument(name,type=Path)
    proposal=commands.add_parser('propose',help='Keep physical passes and choose new subprofiles for unresolved entries')
    proposal.add_argument('directory',type=Path);proposal.add_argument('base');proposal.add_argument('out',type=Path)
    proposal.add_argument('--previous',nargs='+',required=True);proposal.add_argument('--subsets',nargs='+',type=Path,required=True)
    args=cli.parse_args()
    if args.action=='propose':propose(args.directory,args.base,args.previous,args.subsets,args.out)
    elif args.action=='subset':replace_subset(args.base,args.subset,args.out)
    else:preserve(args.directory,args.newer,args.previous,args.out)
