"""Contract tests for the actual-D replay design and verified-only lookup."""
import numpy as np
import pytest

from workbench.research.experiments.hug_diameter import wide_design as design
from workbench.research.experiments.hug_diameter import wide_library as library
from workbench.research.experiments.hug_diameter import wide_measurements as measures
from workbench.research.experiments.hug_diameter import wide_protocol as protocol


def terminal(**updates):
    record=dict(success=True, reason='success', tick=1999, duration_s=20.,
                grasp=True, lift=True, grasp_tick=1100, hold_start_tick=1500,
                tracking_fault=[False]*4, hold_s=5., contact_fraction=.8, slip_mm=10.,
                clearance_mm=20., joint_fault=False, fault_links=None,
                terminal_q=[-.002, np.deg2rad(5), 0., 0.])
    return dict(record, **updates)


def test_last_verified_tick_is_included_only_once():
    assert measures.strict_reason(terminal())=='success'
    assert measures.strict_reason(terminal(tick=2000))=='deadline'
    assert measures.strict_reason(terminal(grasp_tick=1501))=='post_grasp_unverified'
    assert measures.strict_reason(terminal(hold_start_tick=1501))=='post_grasp_unverified'
    assert measures.strict_reason(terminal(tracking_fault=[False,False,True,False]))=='tracking_error'
    assert measures.strict_reason(terminal(success=False,reason='timeout'))=='timeout'
    for k,v in [('slip_mm',10.001),('clearance_mm',19.999),('contact_fraction',.7999),
                ('fault_links',['housing','cylinder']),('hold_s',4.99)]:
        assert measures.strict_reason(terminal(**{k:v}))=='terminal_gate'


class Outer:
    """A command changes with the estimate, never with the actual perturbation."""
    def lattice(self,d):
        pos={'xy_mm':[10.,d+50.], 'root':1, 'feature':'side'}
        return [dict(solutions=[pos], weights=[.2,.4,.4], q_deg=[-47.,-170.],
                     point=i) for i in range(1,46)]

    def methods(self,d,contact,w,choice,*,controls=False):
        path=np.array([[d,*contact['xy_mm'],w[0]]])
        out={choice:path}
        if controls:
            out.update(duplicate=path.copy(), different=path+1)
        return out


@pytest.mark.parametrize('actual,n_signed',[(50,200),(120,240),(250,200)])
def test_truth_displaced_only_after_planning(actual,n_signed,monkeypatch):
    monkeypatch.setattr(design,'strategy',lambda d:'test_rule')
    rows=list(design.tests(Outer(),actual,controls=True,probes=True))
    assert len(rows)==90+n_signed
    assert len([r for r,q in rows if r['split']=='nominal'])==45
    for r,path in rows:
        d,xy=r['estimated_diameter_mm'],r['measured_xy_mm']
        if r['method']=='wide':
            np.testing.assert_array_equal(path[0,:3],[d,*xy])
            if not r['radius'] and actual==d:
                assert r['aliases']==['test_rule','duplicate']
        assert abs(np.linalg.norm(np.subtract(r['xy_mm'],xy))-r['radius'])<1e-10
        if r['radius'] and d!=actual:
            assert r['radius']==abs(d-actual)==2.


def test_measured_ray_does_not_bridge_failed_inner_sample():
    checks=[dict(radius=r,direction=0,mode='fixed',capture=(r!=5),dD=0)
            for r in (0,1,2,5,10,20)]
    out=library.sampled_tolerance(checks)['fixed']
    assert out['xy_sampled_mm']['0']==2 and not out['continuous_guarantee']
    assert out['weakest_sampled_mm'] is None
    subset=[r for r in checks if r['radius'] in (0,1,20)]
    assert library.sampled_tolerance(subset)['fixed']['xy_sampled_mm']['0']==1
    checks[0]['capture']=False
    assert library.sampled_tolerance(checks)['fixed']['xy_sampled_mm']['0']==0
    signed=library.sampled_tolerance([dict(r,dD=2) for r in checks])['fixed']
    assert signed['nominal'] is None and signed['weakest_sampled_mm'] is None


def test_no_geometry_calls_for_out_of_range_inputs():
    lookup=object.__new__(library.WideLibrary)
    for xy,d in [([1,1],49.99),([1,2],250.01),([np.nan,0],100),([1,0],np.nan)]:
        result=lookup.resolve(*xy,d,verified_only=False)
        assert not result['available'] and result['commands'] is None


PRINCIPAL = [f'{tag}-{d}' for d in range(50,251,5) for tag in ('bpair','free-clive')]


def test_only_complete_signed_control_sets_can_enter_final_manifest():
    protocol.check_manifest(PRINCIPAL, [])
    protocol.check_manifest([*PRINCIPAL, 'off-rbaseoff-100', 'zboundary-142',
                             'free-zboundary-142', 'blind-63.1','free-blind-63.1'], [63.1])
    for subset in [PRINCIPAL[:-1], PRINCIPAL[1:], PRINCIPAL[2:]]:
        with pytest.raises(ValueError, match='Missing'):
            protocol.check_manifest(subset, [])


@pytest.mark.parametrize('key', ['pair-50','bpair-50','free-live-50','free-bpair-50','clive-50',
                                 'baseoff-100','free-baseoff-100','off-pair-100','bpair-49',
                                 'zboundary-55','free-zboundary-55','off-zboundary-55',
                                 'zboundary-59','free-zboundary-59','zboundary-059'])
def test_reject_substitution_duplicate_or_unpaired_key(key):
    with pytest.raises(ValueError):
        protocol.check_manifest([*PRINCIPAL,key], [])


def test_boundary_revision_must_match_and_be_unique_per_diameter():
    with pytest.raises(ValueError, match='Unpaired'):
        protocol.check_manifest([*PRINCIPAL,'boundary-143','free-zboundary-143'], [])
    with pytest.raises(ValueError, match='Invalid'):
        protocol.check_manifest([*PRINCIPAL, 'boundary-143', 'free-boundary-143',
                                 'vboundary-143','free-vboundary-143'], [])


def test_trial_key_matches_actual_diameter(tmp_path):
    (tmp_path/'in').mkdir()
    protocol.save(tmp_path/'in'/'bpair-55.json', {'diameter_mm':50})
    with pytest.raises(ValueError, match='actual diameter'):
        protocol.check_inputs(None,tmp_path,'bpair-55')


def test_cannot_freeze_after_observing_the_result(tmp_path):
    (tmp_path/'checksums.sha256').touch()
    for name in protocol.REFERENCE_FILES:
        item = tmp_path/name
        item.parent.mkdir(parents=True, exist_ok=True)
        item.touch()
    (tmp_path/'out').mkdir()
    (tmp_path/'out'/'free-blind-102.4.json').touch()
    with pytest.raises(ValueError,match='retroactively'):
        protocol.freeze(tmp_path,tmp_path,[102.4])
    protocol.freeze(tmp_path,tmp_path,[123.2])
    protocol.freeze(tmp_path,tmp_path,[123.2])
    with pytest.raises(ValueError,match='changed'):
        protocol.freeze(tmp_path,tmp_path,[123.3])
