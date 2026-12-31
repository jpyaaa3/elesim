"""Check the aperture, roll and rail transitions without any Genesis outcomes."""
import json

import numpy as np
import pytest

from workbench.research.experiments.hug_diameter import (
    blend, wide_brake, wide_frontier, wide_intercept, wide_inventory, wide_push, wide_tilt,
)
from workbench.research.experiments.hug_diameter.wide_geometry import digest
from workbench.research.experiments.hug_diameter.wide_sweep import SCALE


def test_no_body_or_history_input_for_upper_closure():
    class Empty:
        def lattice(self, _):
            raise AssertionError('This profile does not need the other chart vertices')

    angle = [-37., -118.6]
    for d in (240, 245, 250):
        family = wide_frontier.choose(d)
        cmd = wide_frontier.solve(Empty(), family, d, angle, [-170., 189.])
        blend.validate(cmd)
        assert np.array_equal(cmd, wide_frontier.solve(Empty(), family, d, angle, [-173., 190.]))
        assert np.allclose(cmd[-1, :2], 0., atol=1e-9)


def test_independent_rail_perturbation_preserves_bends_and_home():
    path = wide_frontier.trajectory(250, [-37., -118.6], wide_push.UPPER)
    result = wide_push.drive(path, 30., 650)
    np.testing.assert_array_equal(result[:, 1:], path[:, 1:])
    np.testing.assert_allclose(result[[0, 650, -1], 0], [-.12, -.03, 0.])
    with pytest.raises(ValueError):
        wide_push.drive(path, 90, 650)


def test_early_interception_leaves_initial_approach_and_loaded_hold_intact():
    path = wide_frontier.trajectory(250, [-37., -118.6], wide_push.UPPER)
    earlier = wide_intercept.intercept(path, 2., 3.)
    original = wide_intercept.intercept(path, 0., 0.)
    np.testing.assert_array_equal(original[:541], earlier[:541])
    np.testing.assert_array_equal(original[825:], earlier[825:])
    np.testing.assert_allclose((earlier[710]-original[710])/SCALE, [0., 0., -2., 3.], atol=1e-9)


def test_short_release_changes_neither_approach_nor_final_opening():
    options = (175., [-40., -141.], [-146., 216.])
    control, _ = wide_tilt.recapture(*options, 0.)
    changed, _ = wide_tilt.recapture(*options, 4.45, catch=924, duration=22)
    np.testing.assert_array_equal(control[:859], changed[:859])
    np.testing.assert_array_equal(control[946:], changed[946:])
    np.testing.assert_allclose((changed[915]-control[915])/SCALE, [0., 0., 0., 4.45], atol=1e-9)


@pytest.mark.parametrize('follow', (False, True))
def test_braking_ends_at_same_grip_with_no_reversal(follow):
    from workbench.research.experiments.hug_diameter.wide_lift_lerp import transfer

    target = [-57.5, -113.8], [-165., 176.26]
    path = transfer(225., *target, *target, pressure=3., duration=200, bow=0., opening=.35)
    smooth = wide_brake.decelerate(path, 100, .45, release=follow)
    np.testing.assert_array_equal(path[:1101], smooth[:1101])
    np.testing.assert_allclose(path[-1], smooth[-1], atol=1e-12)
    assert min(np.diff(smooth[1100:,1])) >= -1e-10
    assert abs(np.diff(smooth[1100:,1], 2)).max() < abs(np.diff(path[1100:,1], 2)).max()


def test_inventory_binds_inputs_before_issuing_replay_instructions(tmp_path):
    (tmp_path/'in').mkdir()
    (tmp_path/'out').mkdir()
    path = tmp_path/'in/experiment-175.npz'
    path.write_bytes(b'placeholder')
    record = dict(diameter_mm=175, input_sha256=digest(path), rows=[dict(lane=0)])
    path.with_suffix('.json').write_text(json.dumps(record))
    file = tmp_path/'out/free-experiment-175.json'
    file.write_text(json.dumps(dict(record, free=True, stance='planted_feedback',
                                    policy_sha256='policy', urdf_sha256='model', seed=71)))
    result = wide_inventory.identify(tmp_path, file, set())
    assert 'wide_probe' in result['command'] and result['command'].endswith(' --planted')
    with pytest.raises(ValueError):
        wide_inventory.identify(tmp_path, file, {file.stem})
    path.write_bytes(b'different')
    with pytest.raises(ValueError):
        wide_inventory.identify(tmp_path, file, set())


def test_intercept_steers_before_the_first_impact_not_during_acquisition():
    base = wide_frontier.trajectory(250, [-37., -118.6], wide_push.UPPER)
    unchanged = wide_intercept.adjust(base, **wide_intercept.adjustments(165, (-149., 200.)))
    np.testing.assert_array_equal(base, unchanged)
    adjusted = wide_intercept.adjust(base, **wide_intercept.adjustments(170, (-149., 200.)))
    np.testing.assert_allclose((adjusted[144]-base[144])/SCALE, [0., -1., 0., 0.], atol=1e-11)
    np.testing.assert_array_equal(adjusted[326:755], base[326:755])
    np.testing.assert_allclose((adjusted[-1]-base[-1])/SCALE, [0., 0., 0., -3.], atol=1e-11)


def test_optimized_coefficients_keep_source_indices_and_fractions():
    family = 'closure_pocket'
    sources = wide_frontier.fit_provenance(family, 246.25)
    assert [v['batch'] for v in sources] == ['fn0-245', 'fn1-250']
    assert [v['index'] for v in sources] == [54, 114]
    assert [v['fraction'] for v in sources] == [.75, .25]
    expected = np.average([wide_frontier.POCKET[245], wide_frontier.POCKET[250]],
                          weights=[.75, .25], axis=0)
    np.testing.assert_allclose(wide_frontier.configuration(family, 246.25)['profile'], expected)


def test_overhang_changes_only_the_load_bearing_tail_and_never_the_gates():
    from workbench.research.experiments.hug_diameter.wide_lift_lerp import transfer
    from workbench.research.experiments.hug_diameter.wide_overhang import support

    target = [-57.5, -113.8], [-165., 176.26]
    path = transfer(225, *target, *target, pressure=3., duration=200, bow=0., opening=.35)
    result = support(path, 225, angle=4., pressure=1.5, duration=125)
    np.testing.assert_array_equal(result[:1101], path[:1101])
    np.testing.assert_array_equal(result[:, [0,2]], path[:, [0,2]])
    assert np.rad2deg(result[-1,1]) == pytest.approx(-4.)
    assert np.min(np.diff(result[1100:,1])) >= -1e-10
    with pytest.raises(ValueError):
        support(path, 225, angle=5.1, pressure=1.5, duration=125)


def test_extra_preload_depends_on_estimated_reach_not_body_mode():
    assert wide_intercept.adjustments(171., [-143., 186.]) == dict(roll=-1., preload=5.)
    assert wide_intercept.adjustments(171., [-143., 246.]) == dict(roll=-1., preload=6.)
    assert wide_intercept.adjustments(170., [-143., 246.]) == dict(roll=-1., preload=3.)


def test_arc_provenance_matches_coefficients_at_upper_edge():
    from workbench.research.experiments.hug_diameter.wide_escape import HIGH, NEAR
    knob = np.asarray(wide_frontier.configuration('closure_pocket', 238.)['profile'])
    expected = .75*np.asarray(NEAR) + .25*np.asarray(HIGH)
    expected[4] -= 24.
    np.testing.assert_array_equal(knob,expected)
    rows = wide_frontier.fit_provenance('closure_pocket',238.)
    assert [(r['batch'],r['index']) for r in rows]==[('fn2-235',0),('fn0-240',89)]
