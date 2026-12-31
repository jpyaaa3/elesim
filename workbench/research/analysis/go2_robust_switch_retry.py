"""Verify a fresh diagonal recheck before the first reduced 50 Hz reference."""
from argparse import ArgumentParser
from pathlib import Path
import json
import numpy as np

from .go2_robust_acceptance_registry import checked_path, read, require, fingerprint
from .go2_robust_acceptance_contribution import contrast
from .go2_robust_acceptance_trials import rescore, check_condition
from .go2_robust_retry_release import outgoing, check_pair
from .go2_robust_switch_attribution import lifts
from .go2_robust_switch_pair import registration, sensors
from .go2_robust_switch_phases import SCORES
from .go2_robust_training_audit import replay


def history(raw,n,feet,*,share=False):
    """Convert delay-free servo data into the measured support coordinates."""
    feedback=raw['robust_feedback']
    require(len(feedback)>=n+7 and np.all(raw['rl_clock'][n:n+7]==np.arange(n,n+7)[:,None]),
            'unobserved handover')
    s=np.column_stack((raw['rows'][n:n+7,1:4],
                       feedback[n:n+7][:,np.r_[3:6,12:16,6:12,16:52]]))
    for age in range(3-n%2):
        pair=outgoing(s[age],feet)
        if pair is not None:
            if share and age and s[age,6:10][pair].sum() <= .5*s[age,6:10].sum():
                continue
            unloaded=(s[age:,6:10][:,pair]<=5.).all(1)
            hits=np.flatnonzero(unloaded[1:] & unloaded[:-1])
            offset=age+int(hits[0])+1 if len(hits) else 6
            return age,offset
    return None,0


def source(folder):
    root=folder.parent
    scores=read(checked_path(folder,'checks/switch.json',SCORES))
    _,rows=registration(folder)
    require(read(folder/'plans/cr02.json')==rows,'changed cases')
    with np.load(folder/'src/home_gait/loaded_stand.npz',allow_pickle=False) as z:
        feet=z['feet']
    for c in rows:
        if c['group']!='T':
            continue
        role=c['name'].split('--')[-1]
        row,=[x for x in scores['rows'] if x['condition']==c['parent']]
        record=row['scores'][role]
        file=checked_path(folder,'results/'+c['name']+'.npz',record['sha256'])
        with np.load(file,allow_pickle=False) as z:
            when,offset=history(z,c['n'],feet)
            require(z['release_offset']==(offset if when==0 else 0),'different baseline delay')
        yield c,record,file,when


def plan(root, job='xp15'):
    if job == 'xp20':
        both = []
        for c in plan(root, 'xp18'):
            for parent in ('cr02', 'xp18'):
                d = dict(c, name=job+'-'+c['name'].replace('xp18-',parent+'-'), veto_retry=True)
                if parent == 'cr02':
                    del d['short_retry'], d['switch_retry']
                both.append(d)
        return both
    require(job in ('xp15','xp18','xp19'), 'unknown switch retry')
    extra = {'short_retry': True} if job == 'xp18' else {}
    records=list(source(root/'cr02'))
    if job=='xp19':
        require(len(records)==24,'missing public continuous trials')
        return [dict(c,name=c['name'].replace('cr02-',job+'-'),switch_retry=True,
                     short_retry=True,share_retry=True) for c,_,_,_ in records]
    cohort={c['parent'] for c,_,_,when in records if when in (1,2)}
    require(len(records)==24 and cohort=={'T01r1-D2-WQ','T05r0-D2-WQ'},'unexpected activation')
    # Preserve all actor arms of the triggered parents and opposite turn.
    cohort.add('T01r1-D2-WE')
    return [dict(c,name=c['name'].replace('cr02-',job+'-'),switch_retry=True,**extra)
            for c,_,_,_ in records if c['parent'] in cohort]


def veto_tick(log):
    pending = None
    for row in log:
        k, stamp, prior, leg, step, mask, _, passed = map(int, row[:8])
        if leg not in (0,1) or mask != 1 << (3-leg):
            pending = None
        elif step:
            pending = None if passed else leg
        elif pending == leg and passed and (row[8] <= 5. or prior+1 != stamp):
            return k
    return None


def check_veto(old, raw):
    expected = veto_tick(old['landing_log'])
    effect = contrast(old,raw,role='veto_retry')
    if expected is None:
        for field in ('write','rows','landing_log','robust_targets','robust_phase','fault'):
            np.testing.assert_array_equal(old[field],raw[field])
    else:
        k = expected
        require(effect['first_write']==k and effect['next_tick'], 'late or absent veto response')
        for key in ('robust_phase','robust_targets'):
            np.testing.assert_array_equal(old[key][:k], raw[key][:k])
        a,b = old['landing_log'],raw['landing_log']
        np.testing.assert_array_equal(a[a[:,0]<k],b[b[:,0]<k])
        expected_row, = a[a[:,0]==k].copy()
        expected_row[7]=0
        np.testing.assert_array_equal(b[b[:,0]==k],expected_row[None])
    return effect


def audit(folder):
    root=folder.parent
    path=folder/'plans'/(folder.name+'.json')
    cases=plan(root, folder.name)
    require(read(path)==cases,'changed cohort')
    prior={c['name']:(c,record,file,age) for c,record,file,age in source(root/'cr02')}
    if folder.name=='xp20':
        scores=read(checked_path(root/'xp18','checks/switch_retry.json',
                         '42197054f563323bdf544ed9baa61a96a1b7f3e0c56f9eaf15bf1e15706ea602'))
        for c in plan(root,'xp18'):
            name=c['name']
            row,=[r for r in scores if r['name']==name]
            file=checked_path(root/'xp18','results/'+name+'.npz',row['sha256'])
            prior[name]=(c,dict(passed=row['score']['status']=='PASS'),file,row['age'])
    ref='src/home_gait/loaded_stand.npz'
    with np.load(checked_path(folder,ref,fingerprint(root/'cr02'/ref)),allow_pickle=False) as z:
        stand=dict(z)
    rows=[]
    for c in cases:
        veto = folder.name=='xp20'
        key = c['name'].removeprefix('xp20-') if veto else c['name'].replace(folder.name+'-','cr02-')
        parent,record,file,age=prior[key]
        check_condition(parent,c)
        result=folder/'results'/(c['name']+'.npz')
        with np.load(result,allow_pickle=False) as z:
            raw=dict(z)
        require(str(raw['plan_hash'])==fingerprint(path) and json.loads(str(raw['case']))==c
                and str(raw['rl_checkpoint'])==c['robust']['sha256'],'wrong registration')
        sensors(raw,c)
        actor=checked_path(folder,'plans/'+Path(c['robust']['path']).name,c['robust']['sha256'])
        error=replay(raw,c,actor,stand['feet'])
        share=c.get('share_retry',False)
        if share:
            with np.load(file,allow_pickle=False) as baseline:
                age,_=history(baseline,c['n'],stand['feet'],share=True)
        when,offset=history(raw,c['n'],stand['feet'],share=share)
        if c.get('short_retry') and when in (1,2):
            offset=min(2,offset)
        if veto and not c.get('switch_retry') and when!=0:
            offset=0
        require(when==age and offset==int(raw['release_offset']),'unexpected handover time')
        with np.load(file,allow_pickle=False) as old:
            effect=check_veto(dict(old),raw) if veto else check_pair(dict(old),raw,c['n'],age)
        if not veto and age in (1,2):
            require(effect['next_tick'] and effect['first_write']==c['n']+2-c['n']%2,
                    'not first changed reference')
        score=rescore(result,c,stand,c.get('ablate','trial'))
        require(score['independent'] and score['solver_free'],'solver dependency')
        stop = raw['rows'][c['n']:]
        displacement = float(1000*np.linalg.norm(stop[-1,1:3]-stop[0,1:3]))
        rear_ticks = int((stop[:,12:14].max(axis=1)<=5).sum())
        rows.append(dict(end_mm=displacement,rear_ticks=rear_ticks,name=c['name'],sha256=fingerprint(result),score=score,original=record['passed'],
                         replay=error,age=age,offset=offset,effect=effect,lifts=lifts(raw,veto_retry=veto)))
    return rows


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__)
    cli.add_argument('folder',type=Path)
    folder=cli.parse_args().folder
    results=audit(folder)
    (folder/'checks/switch_retry.json').write_text(json.dumps(results,indent=2,allow_nan=False)+'\n')
