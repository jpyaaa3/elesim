"""Synthetic solver traces for testing the offline verifier only."""
from dataclasses import replace
from unittest import TestCase

import numpy as np

from workbench.research.analysis.go2_gen2_impact_readback import verify
from workbench.research.experiments.go2_gen2_impact import Impact


class TestReadback(TestCase):
    def setUp(self):
        event = Impact("housing", "slide", (.1, 0., 0.), 10, 5, 2., (0., 1., 0.))
        events = [event, replace(event, start=210, link="base", region="body", impulse_ns=.4)]
        commands, readings, points, roots = [], [], [], []
        for e in events:
            for k, force in enumerate(e.forces(6)):
                root = np.array([.01*k, .1, .2])
                com = root + [.03*k, 0., .1]
                point = com + e.point_local_m
                torque = np.cross(point-com, force)
                commands.append(dict(link=e.link, tick=e.start+k, point_world_m=point,
                                     com_world_m=com, force_world_n=force, torque_world_nm=torque))
                readings.append([np.r_[force, np.cross(point-root, force)]] * 5)
                roots.append(root)
                points.append(point.copy())
        self.trace = dict(events=events, stage=6, ticks=3000, commands=commands,
                          readings=np.array(readings), cleared=np.zeros((len(commands), 6)),
                          root_com=roots, world_points=points)

    def test_moving_link_and_two_deadlines(self):
        first, second = verify(**self.trace)
        self.assertEqual((first["recovery_end"], second["recovery_end"]), (68, 265))
        self.assertAlmostEqual(second["applied"][1], .4)

    def test_cancellation(self):
        x = self.trace["readings"]
        x[9, 1] += x[9, 2]
        x[9, 2] = 0.
        with self.assertRaisesRegex(ValueError, "substep"):
            verify(**self.trace)

    def test_residual_inside_pulse(self):
        self.trace["cleared"][2, 5] = .01
        with self.assertRaisesRegex(ValueError, "uncleared"):
            verify(**self.trace)

    def test_wrong_point(self):
        self.trace["world_points"][3][0] += .01
        with self.assertRaisesRegex(ValueError, "surface"):
            verify(**self.trace)

    def test_wrong_link(self):
        self.trace["commands"][-1]["link"] = "slide"
        with self.assertRaisesRegex(ValueError, "link"):
            verify(**self.trace)

    def test_no_substeps(self):
        self.trace["readings"] = self.trace["readings"][:, :1]
        with self.assertRaisesRegex(ValueError, "measurements"):
            verify(**self.trace)


class TestImpactWindows(TestCase):
    def test_split_and_recheck_after_each_pulse(self):
        from workbench.research.analysis.go2_gen2_disturbance import intervals, tracking_windows
        spans = [[100, 160], [300, 365], [500, 570]]
        self.assertEqual(intervals(spans), ((100, 160), (300, 365), (500, 570)))
        self.assertEqual(tracking_windows([(0, 700)], np.ones((700, 3)), spans),
                         [(0, 100), (160, 210), (160, 300), (365, 415), (365, 500),
                          (570, 620), (570, 700)])

    def test_unobserved_recovery(self):
        from workbench.research.analysis.go2_gen2_disturbance import tracking_windows
        for second in (159, 160, 209):
            with self.assertRaises(ValueError):
                tracking_windows([(0, 700)], np.ones((700, 3)),
                                 [(100, 160), (second, second+60)])

    def test_brake_does_not_add_tracking(self):
        from workbench.research.analysis.go2_gen2_disturbance import tracking_windows
        u = np.ones((700, 3))
        u[155:400] = 0.
        spans = [(100, 160), (510, 570)]
        self.assertEqual(tracking_windows([(0, 100), (400, 700)], u, spans),
                         [(0, 100), (400, 510), (570, 620), (570, 700)])

    def test_force_schedule_is_part_of_condition(self):
        from workbench.research.analysis.go2_robust_acceptance_trials import check_condition
        from workbench.research.support.go2_gen2_criteria import criteria, RANDOM
        case = dict(key="W", gen2_impacts={"stage": 4})
        self.assertEqual(criteria(case), RANDOM)
        with self.assertRaisesRegex(ValueError, "physical condition"):
            check_condition(case, dict(case, gen2_impacts={"stage": 5}))
