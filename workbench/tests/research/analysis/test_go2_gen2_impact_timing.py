from unittest import TestCase

import numpy as np

from workbench.research.analysis.go2_gen2_impact_timing import timing, transfers


def pulse(a):
    return dict(start=a, release=a+12, recovery_end=a+62, passed=True)


class TestTiming(TestCase):
    def setUp(self):
        rows = np.zeros((501, 59))
        rows[:, 0] = np.arange(501)
        rows[:200, 56] = .8
        rows[:100, 10:14] = [95, 0, 0, 105]
        rows[100:, 10:14] = [0, 65, 125, 0]
        trace = np.zeros((500, 39))
        trace[:201, 0] = .8
        costs = np.zeros((500, 4))
        costs[::2, 0] = .1
        writes = np.zeros((500, 19))
        writes[:, 0] = 1.
        self.z = dict(timing=costs, write=writes, rows=rows, trace=trace, entry=224,
                      stages=np.repeat(["cts", "zero", "transfer"], [200, 24, 277]))

    def test_brake_intervals(self):
        report = timing(self.z, 200, [pulse(95), pulse(200)])
        self.assertEqual(report["stop"], dict(request=200, reduced=201, dispatch=202, landing=224))
        exchange, stop = report["windows"]
        self.assertEqual(exchange["transfers"][0]["arriving"], "FR+RL")
        self.assertEqual(exchange["nearest_transfer_ms"], 50)
        self.assertEqual(stop["active_ramp_ticks"], 10)
        self.assertFalse(stop["landing_starts_inside"])
        self.assertTrue(timing(self.z, 200, [pulse(223)])["windows"][0]["landing_starts_inside"])

    def test_post_pulse_contact(self):
        window, = timing(self.z, 200, [pulse(88)])["windows"]
        self.assertEqual(window["transfers"], [])
        self.assertEqual(window["nearest_transfer_ms"], 120)

    def test_no_double_count(self):
        forces = self.z["rows"][:, 10:14]
        forces[50] = [0, 70, 130, 0]
        forces[51:55] = [50, 50, 50, 50]
        forces[55:60] = [0, 0, 190, 0]
        forces[98:100] = 0
        exchange, = transfers(forces)
        self.assertEqual(exchange["first"], 100)
        self.assertEqual(exchange["unloaded_ticks"], 2)

    def test_arm_requires_motion(self):
        self.z.update(arm_target=np.zeros((500, 4)), arm_measured=np.zeros((500, 12)),
                      arm_tracking_ok=True, g2_motion=np.ones((500, 3)))
        self.z["arm_target"][95:, 2] = .01
        self.z["arm_measured"][95:, 2:7] = .008
        self.z["arm_measured"][96:, 0] = .0001
        arm = timing(self.z, 200, [pulse(95)])["windows"][0]["arm"]
        self.assertEqual(arm["following_ticks"], [0, 0, 1, 0])
        self.assertAlmostEqual(arm["measured_travel"][2], .008)

    def test_reject_bad_clock(self):
        self.z["rows"][99, 0] = 98
        with self.assertRaisesRegex(ValueError, "physical time"):
            timing(self.z, 200, [pulse(95)])

    def test_paired_replay_keeps_onset(self):
        from workbench.research.analysis.go2_gen2_impact_timing import anchors, dry_overlap
        a = anchors(self.z, 200, center=100)
        self.assertTrue(all(k % 4 == 0 for k in a.values()))
        self.assertTrue(dry_overlap(self.z, 200, a)["transfer"])
        self.z["rows"][100:140, 10:14] = [100, 0, 0, 100]
        self.assertFalse(dry_overlap(self.z, 200, a)["transfer"])

    def test_weak_support_and_actual_loss(self):
        from workbench.research.analysis.go2_gen2_impact_timing import dry_overlap, support_summary
        at = dict(transfer=96, cruise=60, brake=196)
        self.z["rows"][99, 10:14] = [2., 0., 0., 0.]
        audit = dry_overlap(self.z, 200, at)
        self.assertTrue(audit["arrival"])
        self.assertFalse(audit["transfer"])
        self.assertEqual(support_summary(self.z, 200)["lost_exchanges"], 0)
        self.z["rows"][97:99, 10:14] = 0.
        stats = support_summary(self.z, 200)
        self.assertEqual(stats["lost_exchanges"], 1)
        self.assertEqual(stats["longest_loss_ms"], 20)
        self.assertEqual(stats["loss_spans"], [[97, 99]])

    def exposure(self, phase, start, ticks=500, ground=None):
        from types import SimpleNamespace
        from workbench.research.analysis.go2_gen2_impact_timing import training_overlap
        case = dict(n=200, tail=300, stratum=phase)
        clock = SimpleNamespace(onset=start, deadline=start+62)
        reports = [dict(pulse(start), release=min(ticks,start+12), complete_impulse=ticks>=start+12,
                        observed_recovery=ticks>=start+62)] if ticks>start else []
        trace = dict(self.z, fault="")
        for k in ("write", "trace", "timing"):
            trace[k] = trace[k][:ticks]
        trace["rows"] = trace["rows"][:ticks+1]
        return training_overlap(trace, case, clock, reports, ground)

    def test_signed_exposure_uses_observed_timing(self):
        self.assertTrue(self.exposure("transfer", 89)["delivered"])
        self.assertFalse(self.exposure("transfer", 88)["overlap"])
        self.assertFalse(self.exposure("isolated", 89)["delivered"])
        self.assertTrue(self.exposure("isolated", 88)["delivered"])
        self.z["rows"][99,10:14] = 0
        lost = self.exposure("transfer", 95)
        self.assertEqual(lost["transfer_ticks"], [100])
        self.assertFalse(lost["delivered"])
        self.assertFalse(self.exposure("brake", 190)["delivered"])
        self.assertEqual(self.exposure("brake", 191)["ramp_ticks"], 1)
        self.assertFalse(self.exposure("edge", 197, ground=dict(reached=False))["delivered"])
        self.assertTrue(self.exposure("edge", 197, ground=dict(reached=True))["delivered"])

    def test_interruption_never_counts_as_delivery(self):
        for cut in (2, 95, 96, 106, 107, 156, 157, 499):
            result = self.exposure("transfer", 95, cut)
            self.assertFalse(result["delivered"])
            self.assertEqual(result["observed_ticks"], min(12,max(0,cut-95)))
            self.assertEqual(result["overlap"], True if cut >= 107 else None)
        self.assertIsNone(self.exposure("brake", 195, 209)["overlap"])

    def test_all_requested_arm_axes_must_follow(self):
        self.z.update(arm_target=np.zeros((500,4)), arm_measured=np.zeros((500,12)),
                      arm_tracking_ok=True, g2_motion=np.ones((500,3)))
        self.z["arm_target"][96:, :2] = .01
        self.z["arm_measured"][96:, 0] = .01
        self.assertFalse(self.exposure("arm", 95)["delivered"])
        self.z["arm_measured"][96:, 1] = .01
        self.assertTrue(self.exposure("arm", 95)["delivered"])
