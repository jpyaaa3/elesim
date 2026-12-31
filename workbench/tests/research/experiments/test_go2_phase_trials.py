import json

import numpy as np
import pytest

from workbench.research.analysis import go2_phase_trials as score
from workbench.research.experiments import go2_home_phase as phase
from workbench.research.experiments import go2_phase_trials as study
from workbench.research.experiments.go2_compound_regression import LEG


@pytest.fixture
def inputs(tmp_path):
    sealed,results = tmp_path/'sealed',tmp_path/'results'
    sealed.mkdir()
    results.mkdir()
    old = [dict(key=k,path='RFixed',name=f'full-R-RFixed-{k}-{i:03}',
                source=2 if (k,i) in (('W',15),('S',4)) else 1,wait=i%99,half=0,
                r_home=True,repair_home=True,boot=True,r_group=k,r_research_arm=False)
           for k,count in [('W',160),('S',5)] for i in range(count)]
    new = [dict(c,name='novel-R-RFixed-'+c['key']+'-000',mu=.983) for c in (old[0],old[-5])]
    files = {}
    for lane,cases in [('oldR',old),('newR',new)]:
        path = sealed/(lane+'.json')
        path.write_text(json.dumps(cases))
        files['sealed/'+path.name] = study.digest(path)
        for c in cases:
            np.savez(results/(c['name']+'.npz'),case=json.dumps(c),plan_hash=study.digest(path),
                     freeze=study.PARENT,boot=True,mu=np.full(4,.8*c.get('mu',1.)))
    (sealed/'freeze.json').write_text(json.dumps(dict(id=study.PARENT,files=files)))
    return tmp_path,old,new


def test_changes_only_registered_phase_flag_and_name_and_waits_for_pairs(inputs):
    root,old,new = inputs
    dev = study.register(root)
    assert len(dev)==21
    assert dev==[dict(c,name='phase-'+c['name'],r_phase=True) for c in study.development(old,new)]
    assert study.register(root,verify=True)==dev
    checks = root/'phase/checks'
    fresh = json.loads((checks/'reserved.json').read_text())
    assert [c['key'] for c in fresh]==['W','W','S','S']
    assert len({(c['wait'],c['half'],c['source']) for c in fresh})==4
    assert all(c['half']==1 for c in fresh)
    assert not (root/'phase/plans/phaseTest.json').exists()
    with pytest.raises(FileNotFoundError,match='Missing 21 of 42'):
        score.report(root)
    with pytest.raises(FileNotFoundError):
        study.register(root,'test')
    (checks/'reserved.json').write_text('[]')
    with pytest.raises(ValueError,match='Changed registration'):
        study.register(root)


@pytest.mark.parametrize('field',['wait','mu'])
def test_reject_earlier_unrun_reservation(inputs,field):
    root,_,_ = inputs
    path = root/'other/checks'
    path.mkdir(parents=True)
    c = dict(key='W',wait=67,half=1,source=1) if field=='wait' else dict(mu=.97243)
    (path/'reserved.json').write_text(json.dumps([c]))
    with pytest.raises(ValueError,match='Repeated'):
        study.register(root)


@pytest.mark.parametrize('advance',[[],['S'],['W','S']])
def test_retests_only_eligible_directions_and_all_prior_winners(inputs,monkeypatch,advance):
    root,old,new = inputs
    study.register(root)
    checks = root/'phase/checks'
    pairs = checks/'phaseDev-pairs.csv'
    pairs.write_text('fixture')
    (checks/'decision.json').write_text(json.dumps(dict(registration=study.digest(checks/'registration.json'),
                                                        pairs=study.digest(pairs),advance=advance)))
    held = study.register(root,'test')
    assert len(held)==4*len(advance)
    for a,b in zip(held[::2],held[1::2]):
        assert a['key'] in advance
        assert a==study.corrected(b) or b==study.corrected(a)
    original = {old[54]['name'],old[1]['name'],old[-1]['name'],old[0]['name']}
    monkeypatch.setattr(study,'inspect',lambda path:dict(completed=True,brake_pass=path.stem in original))
    regress = study.register(root,'reg')
    assert regress==[study.corrected(c) for c in old if c['name'] in original and
                     c['key'] in advance and c not in study.development(old,new)]
    assert study.register(root,'reg',verify=True)==regress
    if not advance:
        assert not (root/'phase/plans/phaseTest.json').exists()
        assert not (root/'phase/plans/phaseReg.json').exists()


def test_screen_counts_separate_losses_and_does_not_reward_aborts():
    records = [dict(key=k,cohort='dev',active_ticks=4,base_completed=True,candidate_completed=True,
                    brake='both_failed',stand='retained',distance='both_failed',slip10='lost',
                    net025='gained',mean05='retained',hold05='gained') for k in 'WSS']
    records[1]['net025'] = 'lost'
    table = list(score.summarize(records))
    assert table[0]['lost_slip10']==3
    assert table[0]['base_net025']==1 and table[0]['candidate_net025']==2
    assert score.advance(table)==['W']
    records[0]['candidate_completed'] = False
    assert score.advance(score.summarize(records))==[]
    records[0].update(candidate_completed=True,brake='lost')
    assert score.advance(score.summarize(records))==[]
    records[0].update(brake='gained',net025='retained')
    assert score.advance(score.summarize(records))==['W']


def playback():
    q = np.array([.1,-.1,.1,-.1,.8,.8,1.,1.,-1.5,-1.5,-1.5,-1.5])
    rows = np.zeros((41,59))
    rows[:,20:32] = q
    rows[:,10:14] = [65.,0.,0.,36.]
    writes = np.zeros((40,19))
    writes[:,0:2] = 1
    writes[:,7:] = q[LEG]
    log = np.zeros((19,phase.LOG_WIDTH))
    log[:,0] = np.arange(21,40)
    log[:,8:20] = q
    log[:,1] = .01
    log[0,8:20] = phase.turn(phase.feet_of(q),np.eye(3),-.01)
    writes[21,7:] = log[0,8:20][LEG]
    changed = phase.turn(phase.feet_of(q),np.eye(3),.002)
    log[1,3:7] = [1.,phase.phase_time(1.,.01,0.,22,phase.WINDOW['W']),.002,2.]
    log[1,20:] = changed-q
    static = ('r_ref_body','r_ref_rpy','r_ref_feet','r_ref_joints','r_heading','r_base_table',
              'stand','history0','arm0','mu','r_brake_signature','r_distances','r_target','r_owned','source')
    before = dict(rows=rows,write=writes,**{k:np.zeros(40) for k in static})
    before['r_heading'] = -.01
    after = dict(before,write=writes.copy(),rows=rows.copy(),r_phase_log=log)
    after['write'][22,7:] = changed[LEG]
    return before,after,dict(key='W',n=0)


def test_match_origin_and_motor_change():
    a,b,c = playback()
    result = score.pair(a,b,c)
    assert result['first_tick']==22 and result['active_ticks']==1
    assert result['peak_shift_ms']==2.
    b['rows'][22,1] += 1.e-8
    with pytest.raises(ValueError,match='before intervention'):
        score.pair(a,b,c)


@pytest.mark.parametrize('cause',['support','bound','write','rotation'])
def test_reject_unexplained_actuation(cause):
    a,b,c = playback()
    if cause=='support':
        b['rows'][22,13] = 0.
    if cause=='bound':
        b['r_phase_log'][1,20] = .006
    if cause=='write':
        b['write'][22,7] += .002
    if cause=='rotation':
        b['r_phase_log'][1,5] = .001
    with pytest.raises((ValueError,AssertionError)):
        score.pair(a,b,c)
