"""Compare the native D100 Home rejection pose with independent mesh witnesses."""
import numpy as np

from workbench.research.debug.d100_home_mesh import crossing, compare, separation


def test_strict_triangle_crossings_exclude_separated_and_coplanar_faces():
    a = np.array([[[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]]])
    b = np.array([[[.25, .25, -1.], [.25, .25, 1.], [1., 1., 1.]]])
    assert crossing(a, a) is None
    assert crossing(a, b+2) is None
    for left, right in ((a, b), (b, a)):
        assert crossing(left, right) is not None
        assert separation(left, right) is None
    assert separation(a, a) is None
    bound = separation(a, a + [0., 0., .01])
    assert 0 < bound['lower_bound_m'] <= .01
    assert np.isclose(np.linalg.norm(bound['axis_plate']), 1.)


def test_d100_point_179_crosses_housing_for_each_tested_opening():
    report = compare()
    assert report['point'] == 179 and report['samples'] > 0
    first = report['first_rejection']
    assert first['state'] == 'MARGIN' and first['margin_mm'] == 2.
    assert 1.52 < first['gap_mm'] < 1.53
    assert .66 < first['time_s'] < .68
    assert first['full_stroke_separation']['lower_bound_m'] > .007
    assert [row['stroke_mm'] for row in first['openings']] == [0, 10, 20]
    for row in first['openings']:
        assert row['mesh_crossing'] is None
        assert row['separation']['lower_bound_m'] > row['sphere_gap_m'] > 0
    assert [row['stroke_mm'] for row in report['positions']] == [0, 10, 20]
    for row in report['positions']:
        assert first['time_s'] < .9 < row['time_s'] < 1.
        assert row['sphere_gap_m'] < 0
        assert row['mesh_crossing'] is not None
