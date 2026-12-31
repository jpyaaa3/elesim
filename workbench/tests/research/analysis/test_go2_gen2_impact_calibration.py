from unittest import TestCase

import numpy as np

from workbench.research.analysis.go2_gen2_impact_calibration import replay_counts


class TestReplayCounts(TestCase):
    def setUp(self):
        trace = np.zeros((60, 8), dtype=int)
        trace[:, 0] = np.arange(len(trace))
        trace[:, 4] = -1
        trace[:, 7] = 4
        trace[10:20, 1] = 1
        plain = trace.copy()
        trace[10:22, 2] = 1
        plain[10:22, 3:7] = [1, 0, 3, 1]
        plain[10:20, 4] = 1
        self.a = dict(g2_replay=trace, g2_native="pinned", g2_motion=trace[:, :2])
        self.b = dict(g2_replay=plain, g2_native="pinned", g2_motion=plain[:, :2], write=np.ones((60, 19)))

    def counts(self):
        return replay_counts(self.a, self.b, [dict(start=10, release=22)], "pinned")

    def test_actual_dispatch(self):
        self.assertEqual(self.counts(), dict(force_ticks=12, optimized_ticks=12, ordinary_ticks=12,
                                             native_all=True, fallback_ticks=[], moving_ticks=10))

    def test_no_credit_for_available_but_unused(self):
        self.b["g2_replay"][10, 5] = 0
        self.b["g2_replay"][11, 6] = 0
        self.b["g2_replay"][12, 3:7] = [0, -1, 0, 0]
        result = self.counts()
        self.assertFalse(result["native_all"])
        self.assertEqual(result["fallback_ticks"], [10, 11, 12])

    def test_spurious_event(self):
        self.b["g2_replay"][21, 4] = 1
        with self.assertRaisesRegex(ValueError, "native replay counters"):
            self.counts()

    def test_substep_integrity(self):
        self.a["g2_replay"][10, 7] = 3
        with self.assertRaisesRegex(ValueError, "clock"):
            self.counts()

    def test_hook_around_pulse_only(self):
        self.a["g2_replay"][22, 2] = 1
        with self.assertRaisesRegex(ValueError, "instrumentation"):
            self.counts()

    def test_missing_provenance(self):
        self.b["g2_native"] = "another_binary"
        with self.assertRaisesRegex(ValueError, "clock"):
            self.counts()


class TestPracticeProfile(TestCase):
    def test_arm_clock_does_not_round_to_reference_pose(self):
        import json
        from unittest.mock import patch
        from workbench.research.analysis import go2_gen2_impact_calibration as cal
        from workbench.research.support.go2_gen2_impact_schedule import SEEDS, practice
        from workbench.research.support.go2_gen2_impact_arm import arm_path, impact_start

        draws = [d for d in practice(SEEDS[0]) if d.group == "arm"]
        unaligned = 0
        for i, draw in enumerate(draws):
            q = arm_path(draw, i, 0, 0)
            prior = dict(case=json.dumps(dict(key=draw.key, path="D2", n=420, tail=220)),
                         write=np.zeros((640,19)), fault="", links=["base"],
                         pos=np.arange(161), quat=np.arange(161))
            with self.assertRaisesRegex(ValueError, "planned training arm"):
                cal.practice_profile(draw, prior, "model")
            with patch.object(cal, "Surface") as mesh:
                mesh.return_value.sample.return_value = dict(region=draw.region, link="base",
                    point_local_m=[.01,0.,0.], outward_local=[1.,0.,0.])
                profile, meta = cal.practice_profile(draw, prior, "model", arm_q=q)
                k = impact_start(q, draw.width)
                self.assertEqual(profile["events"][0]["start"], k)
                self.assertEqual(meta["reference_tick"], 4*(k//4))
                self.assertFalse(meta["verified_live"])
                mesh.assert_called_once_with("model", ["base"], k//4, k//4)
                mesh.return_value.exposure.assert_called_once()
                unaligned += bool(k%4)
        self.assertGreater(unaligned, 0)
