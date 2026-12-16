"""Charging a lift that was asked for while barely wrapped.

The wrap-angle gate under the lift was doing two jobs: keeping a shallow grasp
out of the retention test, and pressing the policy to keep closing.  Removing
it -- the robot has no sensor for a wrap angle -- left the second undone, and a
shallow early lift became the cheaper option: ending the episode stops paying
step cost and dodges the chance of a collision.
"""
from __future__ import annotations

import dataclasses

import elesim_sim.rl  # numpy-before-torch ordering
import pytest
import torch

from workbench.research.experiments.wrap_grasp.configs.loader import load_config
from workbench.research.experiments.wrap_grasp.envs.rewards import TERM_NAMES, RewardBook, RewardInputs


@pytest.mark.parametrize("phi,reference,expected", [
    (0., 2., -3.), (.5, 2., -2.25), (1.5, 2., -.75),
    (2., 2., 0.), (3.5, 2., 0.), (.5, 0., 0.),
])
def test_shallow_lift_cost_only_on_the_request_step(phi, reference, expected):
    config = load_config()
    weights = dataclasses.replace(config.reward.weights, lift_too_shallow=-3.)
    book = RewardBook(
        dataclasses.replace(config.reward, weights=weights), n_envs=1, device=torch.device("cpu"),
        wrap_threshold_rad=config.success.coverage_target_rad, shallow_lift_reference_rad=reference,
    )
    zero = torch.zeros(1)
    off = torch.zeros(1, dtype=torch.bool)
    inputs = RewardInputs(
        phi=torch.tensor([phi]), enclosure=zero, surface_dist=zero, object_touch=off,
        non_target_collision=off, terminating_collision=off, object_displacement=zero,
        object_tilt=zero, success=off, lift_armed=off,
    )
    book.reset(None, phi0=inputs.phi, dist0=zero, enclosure0=zero)
    assert "lift_too_shallow" in TERM_NAMES
    for armed, charge in [(False, 0.), (True, expected), (False, 0.)]:
        out = book.step(dataclasses.replace(inputs, lift_armed=torch.tensor([armed])))
        assert out.terms["lift_too_shallow"].item() == pytest.approx(charge), armed
        assert out.total.item() == pytest.approx(weights.step_cost + charge), armed
    assert book.episode_sums()["lift_too_shallow"].item() == pytest.approx(expected)


def test_the_reference_and_weight_are_configurable():
    cfg = load_config(None)
    assert cfg.reward.weights.lift_too_shallow < 0.0
    assert cfg.reward.coverage.shallow_lift_reference_rad > 0.0
    # the gate itself stays off: this replaces it, rather than joining it
    assert cfg.success.lift.trigger_rad == 0.0
