"""Two-bank math only. The upper bank and milestone times are synthetic."""
import json
import shutil

import numpy as np
import pytest

from workbench.research.experiments.hug_diameter import geometry as g, reuse
from workbench.research.experiments.hug_diameter.blend import METHODS, blend, validate


@pytest.fixture
def banks():
    paths = reuse.d100()
    ids = [entry['case_id'] for entry in g.MANIFEST['anchors']]
    lo = dict(diameter_mm=100, vertices=g.D100_VERTICES, paths=paths, case_ids=ids,
              events=[0, 490, 750, 787, 2000])
    hi = dict(diameter_mm=150, vertices=g.D150_VERTICES, paths=paths[::-1].copy(),
              case_ids=['a', 'b', 'c'], events=[0, 720, 720, 1010, 2000])
    return lo, hi


@pytest.mark.parametrize('method', METHODS)
def test_exact_anchors_and_provenance(banks, method):
    lo, hi = banks
    for bank in banks:
        reference = lo if method == 'd100' else bank
        for i, q in enumerate(bank['vertices']):
            path, info = blend(method, q, bank['diameter_mm'], lo, hi, bank['vertices'])
            np.testing.assert_array_equal(path, reference['paths'][i])
            assert info['weights'] == np.eye(6)[i + (3 if reference is hi else 0)].tolist()
            assert info['refs'] == lo['case_ids'] + hi['case_ids']
            assert json.loads(json.dumps(info, allow_nan=False)) == info
            validate(path)


@pytest.mark.skipif(not shutil.which('node'), reason='Node.js unavailable')
def test_solver_xy_round_trip_restores_d100_commands(banks):
    lo, hi = banks
    groups = g.inverse_many([a['xy_mm'] for a in g.MANIFEST['anchors']], 100)
    for i, group in enumerate(groups):
        path, _ = blend('chart', group[0]['q_deg'], 100, lo, hi, lo['vertices'])
        np.testing.assert_array_equal(path, lo['paths'][i])


def test_same_q_uses_independent_triangles_and_ignores_permutation(banks):
    lo, hi = banks
    # D100's centroid has different interior coordinates in the enlarged triangle.
    q = np.mean(lo['vertices'], axis=0)
    hi['vertices'] = np.array(lo['vertices'], float)
    hi['vertices'][1] += hi['vertices'][1] - hi['vertices'][0]
    path, info = blend('same_q', q, 110, lo, hi, None)
    wl, wh = [1/3]*3, [1/2, 1/6, 1/3]
    assert info['lower_weights'] == pytest.approx(wl)
    assert info['upper_weights'] == pytest.approx(wh)
    expected = .8 * np.tensordot(wl, lo['paths'], axes=1) + .2 * np.tensordot(wh, hi['paths'], axes=1)
    np.testing.assert_allclose(path, expected, rtol=0, atol=2e-14)
    for key in ('vertices', 'case_ids', 'paths'):
        hi[key] = hi[key][::-1]
    permuted, info = blend('same_q', q, 110, lo, hi, None)
    np.testing.assert_allclose(permuted, path, rtol=0, atol=2e-14)
    assert info['upper_weights'] == pytest.approx(wh[::-1])


def test_reject_extrapolation_and_malformed_inputs(banks):
    lo, hi = banks
    q = lo['vertices'][0]
    with pytest.raises(ValueError, match='outside_upper_triangle'):
        blend('same_q', q, 125, lo, hi, None)
    with pytest.raises(ValueError, match='outside_lower_triangle'):
        blend('same_q', hi['vertices'][0], 125, lo, hi, None)
    with pytest.raises(ValueError, match='outside_chart_triangle'):
        blend('nearest', q, 125, lo, hi, g.transported(125))
    with pytest.raises(ValueError, match='Degenerate'):
        blend('chart', q, 125, lo, hi, [q]*3)
    for d in (99.999, 150.001, np.nan, np.inf):
        with pytest.raises(ValueError, match='diameter'):
            blend('d100', q, d, lo, hi, lo['vertices'])
    with pytest.raises(ValueError, match='unknown_blend_method'):
        blend('other', q, 100, lo, hi, None)
    with pytest.raises(ValueError, match='q_deg'):
        blend('same_q', [q], 100, lo, hi, None)
    hi['paths'][2, 400, 0] = np.nan
    with pytest.raises(ValueError, match='bank paths'):
        blend('chart', g.transported(125)[1], 125, lo, hi, g.transported(125))


def test_chart_nearest_and_reuse_on_different_slices(banks):
    lo, hi = banks
    w = np.array([.25, .625, .125])
    lower, upper = [np.tensordot(w, b['paths'], axes=1) for b in banks]
    for d, nearest in ((122.5, lower), (125., lower), (125.001, upper)):
        alpha = (d - 100) / 50
        vertices = np.asarray(g.transported(d)) + [0., 1.25]
        for method, expected in [('chart', (1-alpha)*lower + alpha*upper),
                                 ('nearest', nearest), ('d100', lower)]:
            y, info = blend(method, w @ vertices, d, lo, hi, vertices)
            assert info['alpha'] == alpha and sum(info['weights']) == pytest.approx(1.)
            np.testing.assert_allclose(y, expected, rtol=0, atol=2e-14)


def test_fractional_phase_knots_preserve_saturated_speed_and_coincident_events(banks):
    lo, hi = banks
    # Both rolls move at full speed until their respective milestones.
    # Rounding their halfway knot down would force an overspeed.
    tick = np.arange(2001)
    for bank, stop in ((lo, 100), (hi, 67)):
        bank['events'] = [0, stop, stop, 110 if bank is lo else stop, 2000]
        bank['paths'][:, :, 1] = -.01 * np.minimum(tick, stop)
    v = g.transported(125)
    path, info = blend('phase', v[1], 125, lo, hi, v)
    assert info['phase_knots'] == [0, 83.5, 83.5, 88.5, 2000]
    np.testing.assert_allclose(path[:, 1], -.01 * np.minimum(tick, 83.5), atol=1e-14, rtol=0)
    assert np.abs(np.diff(path[:, 1])).max() <= .01 + 1e-14
    validate(path)


@pytest.mark.parametrize('events', [[0, 2000], [0, 2, 1, 3, 2000], [0, 1, 2, 3, 1999],
                                    [0, 1, 2, np.nan, 2000], None])
def test_phase_rejects_invalid_event_correspondence(banks, events):
    lo, hi = banks
    hi['events'] = events
    v = g.transported(125)
    with pytest.raises(ValueError, match='event_knots'):
        blend('phase', v[1], 125, lo, hi, v)
    blend('chart', v[1], 125, lo, hi, v)


def test_phase_grid_preserves_bounds_and_linear_variation(banks):
    lo, hi = banks
    for d in [100.01, 125.5, 149.99]:
        v = g.transported(d)
        for row in g.lattice(v):
            path, info = blend('phase', row['q_deg'], d, lo, hi, v)
            validate(path)
            assert np.all(np.diff(info['phase_knots']) > 0)
            assert np.abs(np.diff(path[:, 0])).sum() <= .12 + 1e-9


def test_phase_has_no_timing_jump_next_to_a_training_diameter(banks):
    lo, hi = banks
    for d, bank in [(100 + 1e-8, lo), (150 - 1e-8, hi)]:
        v = g.transported(d)
        path, _ = blend('phase', v[0], d, lo, hi, v)
        np.testing.assert_allclose(path, bank['paths'][0], atol=1e-8, rtol=0)


def test_validate_rejects_unsafe_commands(banks):
    original = banks[0]['paths'][0]
    with pytest.raises(ValueError, match='shape'):
        validate(original[:-1])
    for index, value, reason in [((0, 0), -.1199, 'Home'), ((1, 1), .02, 'slew'),
                                 ((1, 2), -1., 'position'), ((1, 3), np.nan, 'finite')]:
        path = original.copy()
        path[index] = value
        with pytest.raises(ValueError, match=reason):
            validate(path)
    path = original.copy()
    path[:, 0] = np.interp(np.arange(len(path)), [0, 300, 600, 1000], [-.12, 0, -.08, 0])
    with pytest.raises(ValueError, match='cumulative linear'):
        validate(path)


def test_brace_changes_only_lift_bend_and_square_only_roll(banks):
    lo,hi=banks
    lo['events']=[0,490,750,760,787,2000]
    hi['events']=[0,720,720,780,1010,2000]
    vertices=(np.array(lo['vertices'])+np.array(hi['vertices']))/2
    def make(name):
        return blend(name,vertices[0],125,lo,hi,vertices)[0]
    phase=make('phase')
    delta=make('brace')-phase
    assert np.all(delta[:771]==0)
    assert np.all(delta[:,[0,1,3]]==0)
    assert np.rad2deg(delta[-1,2])*5==pytest.approx(-6.)
    delta=make('square')-phase
    assert np.all(delta[:,[0,2,3]]==0)
    assert np.all(delta[:,1]<=0)
