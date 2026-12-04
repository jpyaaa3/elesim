"""S/C-independent shaping uses simultaneous opposing contact, not wrap angle."""
import math
from types import SimpleNamespace

import elesim_sim.rl  # numpy before torch
import pytest
import torch

from elesim_sim.rl.configs.loader import load_config
from elesim_sim.rl.envs.contacts import ContactClassifier
from elesim_sim.rl.envs.grasp_quality import antipodal_quality
from elesim_sim.rl.envs.rewards import RewardBook, RewardInputs
from elesim_sim.rl.scene import LinkIndex


def quality(points, hits=None, axis=(0., 0., 1.)):
    points = torch.tensor([points], dtype=torch.float32)
    hits = torch.ones(points.shape[:2], dtype=torch.bool) if hits is None else torch.tensor([hits])
    return antipodal_quality(points, hits, torch.zeros(1, 3), torch.tensor([axis]), mu=.5)


def test_opposite_contacts_score_one_while_one_contact_or_same_side_scores_zero():
    assert quality([[-.05, 0, 0], [.05, 0, 0]]).item() == pytest.approx(1)
    assert quality([[-.05, 0, 0], [.05, 0, 0]], [True, False]).item() == 0
    assert quality([[.05, 0, 0], [.049, .005, 0]]).item() == 0
    assert quality([[.05, 0, 0], [.05, 0, 0]]).item() == 0


def test_tilt_and_translation_do_not_change_contact_quality():
    assert quality([[0, 0, -.05], [0, 0, .05]], axis=(0., 1., 0.)).item() == pytest.approx(1)
    points = torch.tensor([[[1.95, -3., 4.], [2.05, -3., 4.]]])
    translated = antipodal_quality(points, torch.ones(1,2,dtype=torch.bool),
        torch.tensor([[2., -3., 4.]]), torch.tensor([[0.,0.,1.]]), mu=.5)
    assert translated.item() == pytest.approx(1)


def test_contact_classifier_uses_actual_locations_and_distinct_allowed_links():
    links = LinkIndex(robot_all=(0, 1, 2), arm=(0, 1, 2), go2=(), object_=(3,),
        floor=(), support=(), segment2_mid=1, arm_local=(0, 1, 2),
        name_by_index={0:'node3', 1:'gripper_base', 2:'housing'})
    raw = dict(valid_mask=torch.tensor([[True, True, True]]),
        link_a=torch.tensor([[0, 1, 2]]), link_b=torch.tensor([[3, 3, 3]]),
        force_a=torch.tensor([[[1.,0,0],[-1.,0,0],[4.,0,0]]]),
        penetration=torch.zeros(1, 3),
        position=torch.tensor([[[-.05,0,0],[.05,0,0],[0,.05,0]]]))
    scene = SimpleNamespace(links=links, device='cpu', robot=SimpleNamespace(get_contacts=lambda **_:raw))
    snap = ContactClassifier(scene, grasp_reward=True).classify(1)
    assert snap.grasp_hits.tolist() == [[True, True, False]]
    torch.testing.assert_close(snap.contact_points[0, :2], raw['position'][0, :2])
    assert antipodal_quality(snap.contact_points, snap.grasp_hits, torch.zeros(1,3),
                             torch.tensor([[0.,0.,1.]]), mu=.5).item() == pytest.approx(1)


def test_target_depth_excludes_fixed_go2_floor_and_invalid_contact_rows():
    links = LinkIndex(robot_all=(0,1), arm=(0,), go2=(1,), object_=(2,), floor=(3,),
                      support=(), segment2_mid=0, arm_local=(0,),
                      name_by_index={0:'node0',1:'base'})
    raw = dict(valid_mask=torch.tensor([[True,True,False]]),
               link_a=torch.tensor([[0,1,0]]), link_b=torch.tensor([[2,3,2]]),
               force_a=torch.ones(1,3,3), penetration=torch.tensor([[.001,.1,.2]]))
    scene = SimpleNamespace(links=links,device='cpu',robot=SimpleNamespace(get_contacts=lambda **_:raw))
    snap = ContactClassifier(scene).classify(1)
    assert snap.max_penetration.item() == pytest.approx(.1)
    assert snap.max_target_penetration.item() == pytest.approx(.001)


def inputs(**kwargs):
    v = dict(phi=torch.zeros(1), enclosure=torch.zeros(1), surface_dist=torch.zeros(1),
        object_touch=torch.ones(1,dtype=torch.bool), non_target_collision=torch.zeros(1,dtype=torch.bool),
        terminating_collision=torch.zeros(1,dtype=torch.bool), object_displacement=torch.zeros(1),
        object_tilt=torch.zeros(1), success=torch.zeros(1,dtype=torch.bool))
    v.update(kwargs)
    return RewardInputs(**v)


def book():
    cfg=load_config()
    b=RewardBook(cfg.reward,n_envs=1,device=torch.device('cpu'),
                 wrap_threshold_rad=cfg.success.coverage_target_rad)
    b.reset(None,phi0=torch.zeros(1),dist0=torch.zeros(1),enclosure0=torch.zeros(1))
    return b


def test_small_wrap_angle_is_not_penalized_with_opposing_contact():
    b=book()
    out=b.step(inputs(contact_quality=torch.ones(1),lift_armed=torch.ones(1,dtype=torch.bool)))
    assert out.terms['contact_progress'].item()>0
    assert out.terms['unsupported_lift'].item()==0
    assert out.terms['lift_too_shallow'].item()==0
    assert not out.termination_reason['success'].item()  # only actual lift can succeed


def test_unsupported_lift_is_penalized_even_with_large_wrap_angle():
    out=book().step(inputs(phi=torch.tensor([2*math.pi]), contact_quality=torch.zeros(1),
                          lift_armed=torch.ones(1,dtype=torch.bool)))
    assert out.terms['unsupported_lift'].item()<0


def test_repeated_contact_does_not_farm_reward_and_release_cancels_progress():
    b=book()
    gain=b.step(inputs(contact_quality=torch.ones(1))).terms['contact_progress']
    held=b.step(inputs(contact_quality=torch.ones(1))).terms['contact_progress']
    lost=b.step(inputs(contact_quality=torch.zeros(1))).terms['contact_progress']
    assert held.item()==0
    assert (gain+lost).item()==pytest.approx(0)


def test_partial_reset_keeps_other_environments_contact_baseline():
    cfg=load_config();b=RewardBook(cfg.reward,n_envs=2,device=torch.device('cpu'),wrap_threshold_rad=3)
    b.reset(None,phi0=torch.zeros(2),dist0=torch.zeros(2),enclosure0=torch.zeros(2),
            contact_quality0=torch.tensor([.2,.8]))
    b.reset(torch.tensor([0]),phi0=torch.zeros(1),dist0=torch.zeros(1),enclosure0=torch.zeros(1),
            contact_quality0=torch.tensor([.4]))
    assert b._state.contact_prev.tolist()==pytest.approx([.4,.8])


def test_failed_lift_terminates_with_a_failure_cost_instead_of_waiting_for_timeout():
    out=book().step(inputs(test_failed=torch.ones(1,dtype=torch.bool)))
    assert out.terminate.item()
    assert out.termination_reason['retention'].item()
    assert not out.termination_reason['success'].item()
    assert out.terms['failed_lift'].item()<0
