"""The precision experiments may add only interventions to registered controls."""
import csv
import json

import numpy as np
import pytest

from workbench.research.experiments import go2_precision_trials as trial
from workbench.research.analysis import go2_precision_trials as score


def case(key,i):
    return dict(name=f'full-R-RFixed-{key}-{i:03d}',key=key,path='RFixed',suite='R',r_home=True,
                r_group=('back5' if key=='S' else 'brake140' if i<140 else 'brake20'),
                boot=True,repair_home=True,r_research_arm=False,cmd=[.8 if key=='W' else -.8,0.,0.],
                n=4,tail=220,phase=i%24,half=i%2,wait=50+i,heading=-.06)


@pytest.fixture
def registered(tmp_path):
    sealed = tmp_path/'sealed'
    sealed.mkdir()
    old = [case(k,i) for k,n in (('W',160),('S',5)) for i in range(n)]
    dev = [dict(case(k,0),name=f'novel-R-RFixed-{k}-000',mu=.983) for k in 'WS']
    files = {}
    for name,rows in (('newR',dev),('oldR',old),('plan',dev+old)):
        path = sealed/(name+'.json')
        path.write_bytes(trial.encode(rows))
        files['sealed/'+path.name] = trial.digest(path)
    (sealed/'freeze.json').write_bytes(trial.encode(dict(id=trial.PARENT,files=files)))
    return tmp_path,dev,old


def test_inputs_are_immutable_and_inherit_only_the_intended_changes(registered):
    root,dev,old = registered
    plans = trial.register(root)
    assert plans['dev']==[dict(c,name='precise-'+c['name'],r_precision=True) for c in dev]
    assert len(plans['test'])==8
    assert 'reg' not in plans
    table = {c['name']:c for c in old}
    for i,(suffix,mu) in enumerate(trial.FRESH):
        base = dict(table['full-R-RFixed-'+suffix],name='fresh-R-RFixed-'+suffix,mu=mu)
        assert plans['test'][2*i:2*i+2][::(-1)**i]==[base,trial.corrected(base)]
    assert trial.register(root,verify=True)==plans
    reserve = root/'precision/checks/reserved.json'
    reserve.write_bytes(reserve.read_bytes()+b' ')
    with pytest.raises(ValueError,match='Changed registration'):
        trial.register(root)


def test_old_controls_must_exist_before_registering_regression(registered):
    root,_,_ = registered
    trial.register(root)
    with pytest.raises(FileNotFoundError,match='165/165'):
        trial.register(root,regress=True)
    assert not (root/'precision/plans/precisionReg.json').exists()
    assert not (root/'precision/checks/selection.json').exists()


def test_regression_includes_all_retained_and_exactly_two_extra_sentinels(registered,monkeypatch):
    root,_,old = registered
    trial.register(root)
    raw = root/'results'
    raw.mkdir()
    prior = {'full-R-RFixed-W-001','full-R-RFixed-W-140','full-R-RFixed-S-004'}
    for c in old:
        np.savez(raw/(c['name']+'.npz'),case=json.dumps(c),plan_hash=trial.digest(root/'sealed/oldR.json'),
                 freeze=trial.PARENT,boot=True,mu=np.full(4,.8))
    monkeypatch.setattr(trial,'inspect',lambda f:dict(completed=True,brake_pass=f.stem in prior))
    reg = trial.register(root,regress=True)['reg']
    expected = prior | trial.SENTINELS
    assert len(reg)==len(expected)
    assert [trial.corrected(c) for c in old if c['name'] in expected]==reg
    assert trial.register(root,regress=True,verify=True)['reg']==reg
    # A changed source must not silently reselect a new subset.
    with (raw/(old[0]['name']+'.npz')).open('ab') as file:
        file.write(b' ')
    with pytest.raises(ValueError,match='Changed registration'):
        trial.register(root,regress=True,verify=True)


def test_registered_friction_and_solver_identity_are_verified(tmp_path):
    path = tmp_path/'fresh-R-RFixed-W-122.npz'
    control = dict(case('W',122),name=path.stem,mu=1.0267)
    def check(mu,plan,freeze):
        np.savez(path,case=json.dumps(control),mu=mu,plan_hash=plan,freeze=freeze,boot=True)
        trial.check_trace(path,control,'study','')
    correct = np.full(4,.8*1.0267)
    check(correct,'study','')
    with pytest.raises(ValueError,match='friction'):
        check(np.r_[correct[:3],.8],'study','')
    with pytest.raises(ValueError,match='Unregistered'):
        check(correct,'other','')
    with pytest.raises(ValueError,match='Unregistered'):
        check(correct,'study',trial.PARENT)


def test_outcomes_preserve_losses_and_keep_holdout_denominators_separate():
    records = []
    for group,old,new in [('reg',True,False),('reg',False,True),('reg',True,True),
                          ('dev',False,False),('test',False,True)]:
        records.append(dict(cohort=group,decision=score.outcome(old,new),base_primary_pass=old,
                            sentinel=not old,base_completed=True,candidate_completed=new,key='W',
                            source_group='brake140',candidate_stand_ok=new,candidate_slip_mm=10. if new else None,
                            candidate_cycle_net_deg=.25 if new else None))
    rows = {(r['cohort'],r['scope']):r for r in score.summarize(records)}
    reg = rows['reg','all']
    assert (reg['pairs'],reg['lost'],reg['gained'],reg['retained'])==(3,1,1,1)
    assert reg['candidate_pass']==reg['candidate_slip10']==reg['candidate_net025']==2
    assert rows['reg','prior_pass']['pairs']==2 and rows['reg','sentinel']['pairs']==1
    assert rows['test','all']['gained']==1 and rows['dev','all']['gained']==0


def test_no_missing_records_excluded_from_the_pair_count(registered):
    root,_,_ = registered
    trial.register(root)
    with pytest.raises(FileNotFoundError,match='Missing 8 of 8'):
        score.report(root,'test')
    assert not list((root/'precision/checks').glob('*.csv'))


def test_operating_state_must_match_until_first_physical_correction(tmp_path,monkeypatch):
    c = case('S',0)
    n = c['n']
    common = {k:np.zeros(2) for k in ('r_ref_body','r_ref_rpy','r_heading','r_base_table','stand',
                                     'history0','arm0','mu')}
    common.update(rows=np.zeros((n+10,59)),write=np.zeros((n+9,19)),r_target=np.zeros((n+9,12)),
                  r_owned=np.zeros(n+9))
    a,b = [tmp_path/(x+'.npz') for x in ('a','b')]
    np.savez(a,**common)
    log = np.zeros((9,30))
    log[:,0] = np.arange(9)
    log[3,1] = 2.
    log[3,20] = .002
    common['write'][n+3,8] = .1
    monkeypatch.setattr(score,'pair',lambda a,b:dict(first_write_after_stop=3,intervention_ticks=[3],
                                                    peak_added_force_N=1.,peak_added_goal_rad=.002))
    np.savez(b,r_precision_log=log,**common)
    assert score.match(a,b,c)['unchanged_ticks']==n+3
    common['r_target'][n+2,4] = .01
    np.savez(b,r_precision_log=log,**common)
    with pytest.raises(ValueError,match='before activation'):
        score.match(a,b,c)


def test_confirm_paired_csv_and_summary_are_fixed_after_first_evaluation(registered,monkeypatch):
    root,_,_ = registered
    plans = trial.register(root)
    results = root/'precision/results'
    results.mkdir()
    for c in plans['test']:
        (results/(c['name']+'.npz')).touch()
    def result(path,c,h,f):
        assert h==trial.digest(root/'precision/plans/precisionTest.json') and f==''
        success = bool(c.get('r_precision'))
        return dict(name=c['name'],walk_mirror_pass=True,primary_pass=success,
                    slip_mm=8. if success else 11.,cycle_net_deg=.13,stop_error_m=.03,
                    hold_yaw_deg=.20,stand_ok=True,stand_s=1.,completed=True)
    monkeypatch.setattr(score,'verify_run',result)
    monkeypatch.setattr(score,'match',lambda *args:dict(intervention_count=1))
    first = score.report(root,'test')
    assert first==score.report(root,'test')
    report = root/'precision/checks/precisionTest-summary.csv'
    with report.open() as stream:
        rows = list(csv.DictReader(stream))
    assert [(r['scope'],r['pairs'],r['gained']) for r in rows]==[
        ('all','4','4'),('W','2','2'),('S','2','2')]
    with pytest.raises(ValueError,match='Previously recorded'):
        score.save_table(report,[dict(changed=True)])


def test_balanced_validation_uses_only_new_reverse_friction_pairs(registered):
    from workbench.research.analysis.go2_balance_trials import reserve
    _,_,old = registered
    held = reserve(old)
    assert [c['key'] for c in held]==['S','S']
    assert len({c['mu'] for c in held}-{c['mu'] for c in trial.reserve(old)})==2
    for c in held:
        ref = next(r for r in old if r['name']==c['name'].replace('balance-', 'full-'))
        assert c==dict(ref,name=c['name'],mu=c['mu'])


def test_changed_archived_controller_cannot_validate_old_scores(registered,monkeypatch):
    root,_,_ = registered
    out = root/'precision'
    (out/'src').mkdir(parents=True)
    archived = out/'src/go2_home_precision.py'
    archived.write_bytes(b'old projection')
    monkeypatch.setattr(trial,'ORIGINAL',trial.digest(archived))
    plans = trial.register(root)
    pinned = out/'checks/registration.json'
    pinned.write_bytes(trial.encode(dict(json.loads(pinned.read_text()),controller=trial.ORIGINAL)))
    assert trial.register(root,verify=True)==plans
    archived.write_bytes(b'altered')
    with pytest.raises(ValueError,match='archived'):
        trial.register(root,verify=True)
