"""Small-cylinder hypotheses and command constraints on the pinned D100 policy."""
import shutil

import numpy as np
import pytest

from workbench.research.experiments.hug_diameter import blend, geometry, reuse
from workbench.research.experiments.hug_diameter import (
    wide_small, wide_small_clock, wide_small_edge, wide_small_guard, wide_small_improve,
    wide_small_lead, wide_small_level, wide_small_load, wide_small_refined, wide_small_rule,
    wide_small_scoop, wide_small_settle, wide_small_sync, wide_small_tip,
)
from workbench.research.experiments.hug_diameter.wide_small_audit import (
    STOP_DIAMETER, relative_centre, side_gap, stop_side,
)


@pytest.mark.parametrize('q3', [-55., -58., -65., -74.])
def test_stop_discriminant_and_derivative(q3):
    q = np.deg2rad(q3)
    dstar, _ = geometry.side_discriminant([q3, -180.])
    assert dstar == pytest.approx(STOP_DIAMETER)
    assert stop_side(dstar + 1e-5, q3) is None
    for d in (50., 60., 75., 83., STOP_DIAMETER):
        data = stop_side(d, q3)
        s = data['terminal_s_mm']
        assert side_gap(d, q, -np.pi, s) == pytest.approx(0., abs=1e-10)
        eps = np.deg2rad(.001)
        diff = side_gap(d, q + eps, -np.pi, s) - side_gap(d, q - eps, -np.pi, s)
        assert diff / .002 == pytest.approx(data['jacobian_mm_per_deg'][0], abs=1e-8)
    assert data['mu_min'] == 0 and data['jacobian_mm_per_deg'][0] == 0
    assert data['terminal_s_mm'] == -25.


@pytest.mark.skipif(not shutil.which('node'), reason='Node.js required by the pinned geometry solver')
def test_physical_side_and_terminal_coordinate_match_solver():
    for d in (50, 60, 75, 80, 83):
        row, = geometry.forward([-58, -180], d)
        estimate = stop_side(d)
        assert (row['feature'], row['root']) == ('side', 1)
        for key in ('terminal_s_mm', 'mu_min'):
            assert row[key] == pytest.approx(estimate[key], abs=1e-9)


@pytest.mark.skipif(not shutil.which('node'), reason='Node.js required by the pinned geometry solver')
@pytest.mark.parametrize('d', [50, 60, 75, 83.5, 85, 90, 95, 99.5, 100])
def test_small_paths_preserve_command_limits_and_control(d):
    bank, kernel = reuse.d100(), geometry.load_kernel()
    for point in geometry.lattice():
        weights = np.asarray(point['weights'])
        path = np.tensordot(weights, bank, axes=1)
        before = path.copy()
        initial = wide_small.candidates(d, path, kernel, weights)
        for variant in initial.values():
            blend.validate(variant)
            assert np.array_equal(variant[:, (0, 3)], before[:, (0, 3)])
            if d == 100:
                assert np.array_equal(variant, before)
        if d < 100:
            guarded = wide_small_guard.study(d, path, None, kernel, weights, None, None)
            for variant in guarded.values():
                blend.validate(variant)
                if d < 85:
                    assert np.allclose(variant[:630, 0], before[0, 0])
                    assert np.allclose(variant[1450:, :2], 0)
                else:
                    assert np.array_equal(variant[:841], before[:841])
        assert np.array_equal(path, before)


@pytest.mark.parametrize(('d', 'w'), [(49, [0, 0, 1]), (101, [1, 0, 0]), (60, [-.1, 0, 1.1]),
                                    (75, [0, np.nan, 1]), (75, [1, 0]), (75, [0, 0, 0])])
def test_reject_extrapolation_and_invalid_simplex(d, w):
    with pytest.raises(ValueError, match='convex D100'):
        wide_small.candidates(d, reuse.d100()[0], None, w)


def test_reject_path_that_never_closes():
    home = np.tile(geometry.MANIFEST['home'], (2001, 1))
    with pytest.raises(ValueError, match='does not reach'):
        wide_small.candidates(75, home, None, [1, 0, 0])


@pytest.mark.parametrize('xy', [[-71., 175.], [-75., 187.], [-80.5, 189.5]])
def test_guard_tip_projection_is_a_nominal_command(xy):
    angles, error = wide_small_tip.fit(xy, 50.)
    assert np.linalg.norm(error) < 1e-6
    assert -70 < angles[0] < -38 and -180 <= angles[1] < -165 and 0 <= angles[2] < 30
    args = (50, reuse.d100()[0], None, None, None, None)
    tip = wide_small_tip.study(*args, dict(xy_mm=xy))
    assert np.array_equal(tip['corner_lead'][:, 1], tip['corner_fit'][:, 1])
    assert np.array_equal(tip['corner_bend'][:, 2], tip['corner_fit'][:, 2])
    for path in tip.values():
        assert np.max(abs(path[1450:, :2])) == 0.
        blend.validate(path)


@pytest.mark.skipif(not shutil.which('node'), reason='Node.js required by the pinned geometry solver')
@pytest.mark.parametrize(('d', 'start'), [(60, 1140), (65, 912), (85, 840)])
def test_loaded_controls_change_only_the_bend_after_acquisition(d, start):
    kernel = geometry.load_kernel()
    for p, w in zip(reuse.d100(), np.eye(3), strict=True):
        variants = wide_small_load.study(d, p, None, kernel, w, None, None)
        before = variants['load_mild']
        for value in variants.values():
            assert np.array_equal(value[:start+1], before[:start+1])
            assert np.array_equal(value[:, [0, 1, 3]], before[:, [0, 1, 3]])
            blend.validate(value)


@pytest.mark.parametrize(('d', 'xy'), [(50, [-80., 190.]), (55, [-74., 175.]),
                                       (60, [-78., 200.]), (65, [-80., 210.]),
                                       (70, [-91., 208.]), (85, [-97., 225.])])
def test_lead_control_separates_squeeze_roll_and_loaded_target(d, xy):
    for p in reuse.d100():
        variants = wide_small_lead.study(d, p, None, None, None, None, dict(xy_mm=xy))
        for v in variants.values():
            blend.validate(v)
        reference = variants['lead_bend']
        assert np.array_equal(variants['lead_mild'][:, [0, 1, 3]], reference[:, [0, 1, 3]])
        if d < 85:
            assert np.array_equal(variants['lead_roll'][:, [0, 2, 3]], reference[:, [0, 2, 3]])
            hit = wide_small._closing_tick(reference, -180.)
            assert np.array_equal(reference[:hit+1], variants['lead_wait'][:hit+1])
            assert np.allclose(variants['lead_wait'][hit:hit+21, 2], reference[hit, 2])
            assert variants['lead_roll'][hit, 1] > reference[hit, 1]
        else:
            assert np.array_equal(variants['lead_both'][:, 2], reference[:, 2])
            assert np.array_equal(variants['lead_both'][:, 1], variants['lead_roll'][:, 1])


@pytest.mark.parametrize(('d', 'xy'), [(50, [-80., 190.]), (55, [-74., 175.]),
                                       (60, [-78., 200.])])
def test_tip_forward_intercept_and_post_acquisition_comparisons(d, xy):
    args = (d, reuse.d100()[1], None, None, None, None, dict(xy_mm=xy))
    variants = wide_small_scoop.study(*args)
    for v in variants.values():
        blend.validate(v)
    if d < 60:
        q3 = wide_small_scoop.intercept(xy[1], d)
        theta = np.cumsum(np.repeat(np.deg2rad([q3, -180.]) / 5., 5))
        tip = 50*np.cos(theta).sum() + 35.46*np.sin(theta[-1]) + 89*np.cos(theta[-1])
        assert tip == pytest.approx(xy[1] - 144.5 - d/2*np.sin(np.deg2rad(12.)))
        before, after = variants['scoop'], variants['scoop_press']
    else:
        before = wide_small_tip.study(*args)['corner_bend']
        after = variants['corner_press']
    assert np.array_equal(before[:1141], after[:1141])
    assert np.array_equal(before[:, [0, 1, 3]], after[:, [0, 1, 3]])
    assert np.rad2deg(after[-1, 2]*5) == pytest.approx(-78.)


@pytest.mark.skipif(not shutil.which('node'), reason='Node.js required by the pinned geometry solver')
def test_small_rule_holds_source_commands_at_knots_and_validates_between():
    kernel = geometry.load_kernel()
    ends = {65: -71., 70: -76., 75: -76., 80: -76., 85: -48., 90: -86., 95: -65.}
    for p, w in zip(reuse.d100(), np.eye(3), strict=True):
        knots = {}
        for d in np.arange(65., 100.1, 2.5):
            name, commands = wide_small_rule.rule(d, p, kernel, w, None, None)
            assert name
            blend.validate(commands)
            assert np.array_equal(commands[:, [0, 3]], p[:, [0, 3]])
            if d in ends:
                assert np.rad2deg(commands[-1, 2]*5) == pytest.approx(ends[d])
            if d == 100:
                assert np.array_equal(commands, p)
            if d >= 85:
                assert np.array_equal(commands[:841], p[:841])
                assert np.array_equal(commands[:, 1], p[:, 1])
            knots[d] = commands
        for d in (67.5, 72.5, 77.5, 87.5, 92.5, 97.5):
            assert np.allclose(knots[d], (knots[d-2.5] + knots[d+2.5])/2, atol=1e-12, rtol=0.)
        controls = wide_small_rule.controls(90., p, None, kernel, w, None, None)
        assert np.array_equal(controls['load_48'], knots[85])
        assert np.allclose(controls['load_smooth'], (knots[85]+knots[95])/2)


@pytest.mark.parametrize('d', [49.99, 100.01, np.nan])
def test_small_rule_rejects_other_diameters(d):
    with pytest.raises(ValueError, match='D50'):
        wide_small_rule.rule(d, None, None, None, None, None)


@pytest.mark.parametrize('d,xy', [(50, [-71., 175.]), (50, [-80., 190.]), (55, [-85., 196.]),
                                  (60, [-78., 204.]), (60, [-77., 170.])])
def test_tip_roll_lead_and_follow_up_change_only_the_intended_axes(d, xy):
    for p in reuse.d100():
        args = (d, p, None, None, None, None, dict(xy_mm=xy))
        result = wide_small_sync.study(*args)
        reference = result['sync_late']
        adjusted = result['sync_lead']
        if d == 50:
            assert np.array_equal(reference, wide_small_scoop.study(*args)['scoop_late'])
            name, chosen = wide_small_rule.rule(d, p, None, None, None, args[-1])
            assert name == 'scoop_late' and np.array_equal(chosen, reference)
        assert np.array_equal(reference[:, [0, 2, 3]], adjusted[:, [0, 2, 3]])
        assert np.all(adjusted[:, 1] >= reference[:, 1])
        for name in ['sync_late', 'sync_lead']:
            before, after = result[name], result[name + '_press']
            assert np.array_equal(after[:1141], before[:1141])
            assert np.array_equal(after[:, [0, 1, 3]], before[:, [0, 1, 3]])
            blend.validate(before)
            blend.validate(after)


def test_fixed_body_centre_in_node9_end_frame():
    straight = np.zeros(12)
    straight[0] = -.1
    centre = [.786, .05, .55]
    assert relative_centre(straight, centre) == pytest.approx([30., 50., 40.])
    straight[1] = -np.pi/2
    assert relative_centre(straight, centre) == pytest.approx([30., -40., 50.])


@pytest.mark.parametrize('d,xy', [(55, [-85., 196.]), (60, [-78., 204.])])
def test_retime_preserves_every_command_from_extension_onwards(d, xy):
    for p in reuse.d100():
        args = (d, p, None, None, None, None, dict(xy_mm=xy))
        earlier = wide_small_clock.study(*args)['clock_late']
        before = wide_small_sync.study(*args)['sync_late']
        np.testing.assert_array_equal(earlier[465:1836], before[630:])
        np.testing.assert_array_equal(earlier[268], before[375])
        assert np.all(earlier[1835:] == before[-1])
        speed = np.abs(np.diff(earlier[:466], axis=0)) / wide_small.STEP
        assert speed.max() < .95
        blend.validate(earlier)
        for fraction in [0., .2, .5, 1.]:
            mixed = wide_small_clock.blend_retracted(before, earlier, fraction)
            blend.validate(mixed)
            # At tick 950 the same unwarped path should be exactly 165*f
            # ticks ahead. A wall-clock average would mix approach and lift.
            target = [np.interp(950+165*fraction, blend.TICKS, axis) for axis in before.T]
            np.testing.assert_allclose(mixed[950], target, atol=1e-12)
        with pytest.raises(ValueError, match='retracted'):
            wide_small_clock.retime(p)
        with pytest.raises(ValueError, match='fit'):
            wide_small_clock._clock(before[:376], 100)


@pytest.mark.parametrize('xy', [[-75., 175.], [-80., 195.]])
def test_matched_tip_phases_preserve_knot_commands_and_are_continuous(xy):
    p = reuse.d100()[0]
    sol = dict(xy_mm=xy)
    references = {
        50: wide_small_scoop.study(50., p, None, None, None, None, sol)['scoop_late'],
        55: wide_small_clock.study(55., p, None, None, None, None, sol)['clock_lead'],
        60: wide_small_sync.study(60., p, None, None, None, None, sol)['sync_lead_press'],
    }
    for d, expected in references.items():
        for delta in [-1.e-6, 0., 1.e-6]:
            if d+delta < 50:
                continue
            _, actual = wide_small_rule.rule(d+delta, p, None, None, None, sol)
            blend.validate(actual)
            if not delta:
                assert np.array_equal(actual, expected)
            else:
                np.testing.assert_allclose(actual, expected, atol=1.e-6, rtol=0.)


@pytest.mark.parametrize('d', [50., 55., 60., 62.499])
def test_refined_extension_threshold_matches_static_side_root(d):
    beta = wide_small_improve.side_bend(d)
    assert beta > 33.
    assert stop_side(d, -beta)['terminal_s_mm'] == pytest.approx(89.)
    assert side_gap(d, np.deg2rad(-beta), -np.pi, 89.) == pytest.approx(0., abs=1e-10)


@pytest.mark.parametrize('y', [205., 195., 184.])
def test_refined_d60_respects_the_geometric_extension_clock(y):
    weights = np.array([.25, .5, .25])
    source = np.tensordot(weights, reuse.d100(), axes=1)
    before = source.copy()
    name, path = wide_small_refined.rule(60., source, None, weights, None, {'xy_mm': [-80., y]})
    assert name == 'jaw_clock'
    blend.validate(path)
    assert np.array_equal(before, source)
    full = wide_small_edge.edge(60., source, y)
    if y == 205.:
        assert np.array_equal(path, full)
    elif y == 184.:
        assert np.array_equal(path, wide_small_edge.edge(60., source, y, fast=True))
    else:
        fraction = wide_small_improve.clock_fraction(60., y)
        assert 0. < fraction < 1.
        # From the end of extension through lifting the phase advances
        # continuously, even when the desired boundary is between ticks.
        for tick in (900, 1050):
            target = [np.interp(tick + 50.*fraction, blend.TICKS, axis) for axis in full.T]
            np.testing.assert_allclose(path[tick], target, rtol=0, atol=1.e-12)


@pytest.mark.skipif(not shutil.which('node'), reason='Node.js required by the pinned geometry solver')
def test_refined_rule_preserves_d55_and_retimes_first_unretracted_approach():
    kernel = geometry.load_kernel()
    for source, w in zip(reuse.d100(), np.eye(3), strict=True):
        for y in (175., 190., 198.):
            reference = wide_small_level.seat(wide_small_guard.slowed(source), 55., y,
                                               bearing=12., ease=True)
            _, path = wide_small_refined.rule(55., source, kernel, w, None, {'xy_mm': [-80., y]})
            assert np.array_equal(path, reference)
        # At the changeover only the unloaded clock advances 65 ticks.
        # The previous test assumed the old time origin even after retiming.
        for d in (62.5, 63.):
            args = (d, source, kernel, w, None, None)
            mode, path = wide_small_refined.rule(*args)
            baseline = wide_small_rule.rule(*args)[1]
            assert mode == 'edge_shift'
            np.testing.assert_array_equal(path[0],baseline[0])
            np.testing.assert_array_equal(path[135:-65],baseline[200:])
            np.testing.assert_array_equal(path[-65:],np.repeat(baseline[-1:],65,axis=0))
            np.testing.assert_array_equal(blend.validate(path),path)
        for d in (70., 75., 85., 95.):
            args = (d, source, kernel, w, None, None)
            assert np.array_equal(wide_small_refined.rule(*args)[1], wide_small_rule.rule(*args)[1])


@pytest.mark.skipif(not shutil.which('node'), reason='Node.js required by the pinned geometry solver')
def test_refined_timing_and_opening_keep_the_tested_commands():
    kernel = geometry.load_kernel()
    for p, w in zip(reuse.d100(), np.eye(3), strict=True):
        def command(d):
            return blend.validate(wide_small_refined.rule(d, p, kernel, w, None, {})[1])

        original = wide_small_rule.rule(65., p, kernel, w, None, None)[1]
        assert np.array_equal(command(65.)[135:-65], original[200:])
        assert np.array_equal(command(80.), wide_small.candidates(80., p, kernel, w)['small_press'])
        np.testing.assert_allclose(command(STOP_DIAMETER - 1.e-6), command(STOP_DIAMETER + 1.e-6),
                                   rtol=0., atol=1.e-6)
        assert np.array_equal(command(90.), command(85.))
        assert np.array_equal(command(100.), wide_small_settle.delay(p, 6.))
        assert np.array_equal(command(100.)[:, [0, 2, 3]], p[:, [0, 2, 3]])
