"""Synthetic link dynamics check for the physical-step observer."""
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np

from workbench.research.analysis.go2_gen2_disturbance import impact
from workbench.research.analysis.go2_gen2_impact_readback import verify_trace
from workbench.research.experiments.go2_gen2_impact_trace import ImpactTrace


class Solver:
    def substep(self):
        pass


class TestTrace(TestCase):
    def setUp(self):
        self.solver = Solver()
        self.scene = SimpleNamespace(sim=SimpleNamespace(rigid_solver=self.solver))
        self.robot = Mock()
        self.robot.get_link.side_effect = lambda name: SimpleNamespace(
            name=name, idx_local=0 if name == "base" else 1)
        self.robot.links = [self.robot.get_link("base"), self.robot.get_link("slide")]
        surface = patch("workbench.research.analysis.go2_gen2_impact_readback.Surface")
        self.addCleanup(surface.stop)
        surface.start().return_value.exposure.return_value = dict(visual="slide")
        self.frames = SimpleNamespace(link_origin="origin", link_COM="com")
        self.ab = SimpleNamespace(array=np.ravel, gs=SimpleNamespace(link_ref_frame=self.frames))
        self.robot.get_links_pos.side_effect = lambda **kw: (
            [[self.x, 0., .4] if kw["ref"] == "origin" else [self.x, .01, .4]]*len(kw["links_idx_local"]))
        self.robot.get_links_quat.side_effect = lambda **kw: [[2**-.5, 0., 0., 2**-.5]]*len(kw["links_idx_local"])
        self.robot.apply_links_external_wrench.side_effect = self.apply
        event = dict(region="housing", link="slide", point_local_m=[.05, 0., 0.],
                     outward_local=[1., 0., 0.], start=2, requested_ticks=12, impulse_ns=.6, direction_world=[1., 0., 0.])
        self.profile = dict(events=[event], stage=4, trace_substeps=True)

    def apply(self, *, force, torque, links_idx_local, ref, local):
        self.assertEqual((links_idx_local, ref, local), ([1], "com", False))
        self.load = np.r_[force[0], torque[0] + np.cross([self.x, .01, .1], force[0])]

    def read(self, field):
        if field == "root_COM":
            return np.array([0., 0., .3])
        return -self.load[:3] if field == "cfrc_applied_vel" else -self.load[3:]

    def capture(self, ticks=100):
        trace = ImpactTrace(self.profile, {}, ticks, self.scene, self.robot, self.ab)
        trace._read = self.read
        for k in range(ticks):
            self.x = k*.001
            trace.before(k, True)
            for _ in range(4):
                self.solver.substep()
            self.load = np.zeros(6)
            trace.after(k)
            self.assertNotIn("substep", vars(self.solver))
        self.assertEqual(self.robot.apply_links_external_wrench.call_count, 12)
        return dict(trace.export(), links=np.array(["base", "slide"]))

    def test_signed_training_update_and_replay(self):
        import json
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from workbench.research.experiments.go2_gen2_actor import SHAPE, read, save
        from workbench.research.experiments.go2_robust_train import train

        # Exercise the complete update with a synthetic solver, including
        # substeps, option likelihoods, current-parent binding and restart.
        trace = self.capture(720)
        with TemporaryDirectory() as tmp:
            out = Path(tmp)
            parent = out/"parent.npz"
            pin = save(parent, np.zeros(SHAPE), np.zeros(SHAPE), 3)
            plan = [dict(name=str(sign), split="train", branch="dr226101", train_block=0,
                         train_budget=1440, credit_version=4, credit_mode="same_tick",
                         key="WQ", n=420, tail=300, path="D2", gen2_impacts=self.profile,
                         robust=dict(mode="gen2", sha256=pin, path=str(parent), noise=12,
                                     sign=sign, sigma=.12)) for sign in (1,-1)]

            def simulate(case):
                sign = case["robust"]["sign"]
                rows = np.zeros((721, 59))
                rows[:, 0] = np.arange(721)
                rows[:420, 56:59] = [.8, 0., .8]
                rows[500:, 9] = 1.
                rows[:, 10:14] = 45.
                rows[200:240, 4] = 8. if sign < 0 else 0.
                targets = np.zeros((720, 50))
                targets[:, 0] = np.arange(720)
                writes = np.zeros((720, 19))
                writes[:, 0] = 1.
                options = np.zeros((1, 7+SHAPE[1]))
                options[0, 2:8] = [.12*sign, 0., .12, -.5-np.log(.12*np.sqrt(2.*np.pi)), 0., 1.]
                index = np.full((360, SHAPE[0]), -1)
                index[:, 0] = 0
                np.savez(out/(case["name"]+".npz"), **trace, case=json.dumps(case), fault="",
                         plan_hash="plan", rl_checkpoint=pin, rows=rows, robust_targets=targets,
                         write=writes, knee_z=np.full((721,4),.2), boot=True, attempts=[], prep=[],
                         robust_phase=np.full(720,"walk"), rl_index=index, rl_options=options)

            train(plan, out, simulate, "plan")
            ledger = (out/"dr226101.json").read_bytes()
            batch, = json.loads(ledger)
            self.assertEqual(batch["steps"], 1440)
            actor, _, version = read(out/"dr226101-v4.npz", batch["to_sha256"])
            self.assertEqual(version, 4)
            self.assertGreater(actor[0,0], 0.)
            train(plan, out, self.fail, "plan")
            self.assertEqual((out/"dr226101.json").read_bytes(), ledger)

    def test_trace_to_window(self):
        z = self.capture()
        self.assertEqual(impact(dict(gen2_impacts=self.profile), z, 100), (2, 64))
        z["g2_impact_pose"][1, 0] += .01
        with self.assertRaisesRegex(ValueError, "moving surface"):
            verify_trace(self.profile, z, 100)

    def test_legacy_collision(self):
        for case in ({"push": True}, {"events": [{"type": "push"}]}):
            with self.assertRaises(ValueError):
                ImpactTrace(self.profile, case, 100, self.scene, self.robot, self.ab)

    def test_unhooked_replay(self):
        self.profile["trace_substeps"] = False
        z = self.capture()
        self.assertEqual(z["g2_applied"].shape, (12, 1, 6))
        with self.assertRaisesRegex(ValueError, "unhooked"):
            verify_trace(self.profile, z, 100)

    def test_existing_hook(self):
        self.solver.substep = Mock()
        trace = ImpactTrace(self.profile, {}, 100, self.scene, self.robot, self.ab)
        self.x = 0.
        with self.assertRaisesRegex(RuntimeError, "solver hook"):
            trace.before(2, True)
        self.robot.apply_links_external_wrench.assert_not_called()

    def test_twin(self):
        import json
        from workbench.research.analysis.go2_gen2_impact_readback import verify_pair
        def replay(name):
            z = self.capture()
            z.update(case=json.dumps(dict(name=name, n=70, tail=30, gen2_impacts=self.profile)),
                     rows=np.zeros((101, 59)), write=np.ones((100, 3)), stages=np.zeros(100),
                     fault="", source=np.ones(100), knee_z=np.ones((101, 4)), arm_log=np.zeros(100))
            return z
        traced = replay("trace")
        self.robot.reset_mock()
        self.profile["trace_substeps"] = False
        normal = replay("normal")
        self.assertEqual(verify_pair(traced, normal)[0]["release"], 14)
        normal["write"][20, 0] = 2.
        with self.assertRaisesRegex(ValueError, "changed write"):
            verify_pair(traced, normal)

    def test_missing_pose(self):
        z = self.capture()
        z["g2_onset_poses"][0, 1, 0] += .01
        with self.assertRaisesRegex(ValueError, "inconsistent onset"):
            verify_trace(self.profile, z, 100)

    def test_physical_abort_before_impact(self):
        z = self.capture()
        z.update(fault="body_envelope", g2_wrench="[]", g2_motion=z["g2_motion"][:2])
        for key in ("g2_applied", "g2_cleared", "g2_origin", "g2_onset_poses", "g2_impact_pose"):
            z[key] = z[key][:0]
        self.assertIsNone(impact(dict(n=20, tail=80, gen2_impacts=self.profile), z, 2))
        z["g2_applied"] = np.ones((1, 5, 6))
        with self.assertRaisesRegex(ValueError, "before registered"):
            impact(dict(n=20, tail=80, gen2_impacts=self.profile), z, 2)

    def test_truncated_force_has_no_full_credit(self):
        import json
        z = self.capture()
        z.update(fault="lost_support", g2_wrench=json.dumps(json.loads(z["g2_wrench"])[:4]),
                 g2_motion=z["g2_motion"][:6])
        for key in ("g2_applied", "g2_cleared", "g2_origin", "g2_impact_pose"):
            z[key] = z[key][:4]
        report, = verify_trace(self.profile, z, 6, planned_ticks=100)
        self.assertFalse(report["complete_impulse"])
        self.assertFalse(report["observed_recovery"])
        self.assertEqual(report["recovery_end"], 64)
        z["fault"] = ""
        with self.assertRaisesRegex(ValueError, "unexpected short"):
            verify_trace(self.profile, z, 6, planned_ticks=100)

    def test_training_fault_and_budget_at_each_force_boundary(self):
        import json
        from workbench.research.analysis.go2_gen2_impact_reward import training_prefix
        from workbench.research.experiments.go2_robust_train import episode
        from workbench.research.experiments.go2_gen2_actor import SHAPE

        for ticks in (1, 2, 3, 6, 13, 14, 63, 64, 100):
            case = dict(split="train", train_block=0, credit_version=4, credit_mode="same_tick",
                        key="WQ", n=420, tail=300, path="D2", gen2_impacts=self.profile,
                        training_limit=ticks, robust=dict(mode="gen2", sha256="parent", sigma=.12))
            trace = ImpactTrace(self.profile, case, ticks, self.scene, self.robot, self.ab)
            trace._read = self.read
            for k in range(ticks):
                self.x = k*.001
                trace.before(k, True)
                for _ in range(4):
                    self.solver.substep()
                self.load = np.zeros(6)
                trace.after(k)
            r = np.zeros((ticks+1, 59))
            r[:, 0] = np.arange(ticks+1)
            r[:, 56:59] = [.8, 0., .8]
            t = np.zeros((ticks, 50))
            t[:, 0] = np.arange(ticks)
            writes = np.zeros((ticks, 19))
            writes[:, 0] = 1.
            z = dict(trace.export(), case=json.dumps(case), fault="", rl_checkpoint="parent",
                     links=np.array(["base", "slide"]), rows=r, robust_targets=t, write=writes,
                     knee_z=np.full((ticks+1, 4), .2), robust_phase=np.full(ticks, "walk"),
                     boot=True, attempts=[], prep=[])
            budget, info = training_prefix(case, z)
            actor = np.zeros(SHAPE)
            critic = np.ones(SHAPE)
            options = np.zeros((1, 7+SHAPE[1]))
            options[0, 4:8] = [.12, -np.log(.12*np.sqrt(2.*np.pi)), 1., 1.]
            index = np.full(((ticks+1)//2, SHAPE[0]), -1, dtype=int)
            index[:, 0] = 0
            z.update(rl_options=options, rl_index=index)
            with self.assertRaisesRegex(ValueError, "unregistered impact"):
                episode(z, actor, critic)
            with self.assertRaisesRegex(ValueError, "unregistered impact"):
                episode(z, actor, critic, registered_impact=dict(case, key="WE"))
            data = episode(z, actor, critic, registered_impact=case)
            np.testing.assert_array_equal(data["reward"], budget)
            self.assertTrue(data["timeout"][0])
            self.assertAlmostEqual(data["returns"][0], budget.sum()+1.)
            self.assertTrue(info["truncated"])
            self.assertEqual(info["force_ticks"], max(0, min(ticks, 14)-2))
            self.assertEqual(info["observed_recovery"], ticks >= 64)
            with self.assertRaisesRegex(ValueError, "unexpected short"):
                verify_trace(self.profile, z, ticks, planned_ticks=720)
            z["fault"] = "body_envelope"
            fault, info = training_prefix(case, z)
            data = episode(z, actor, critic, registered_impact=case)
            self.assertTrue(data["failure"][0])
            self.assertAlmostEqual(data["returns"][0], fault.sum())
            self.assertTrue(info["fault"])
            self.assertFalse(info["truncated"])
            self.assertAlmostEqual(budget[-1]-fault[-1], 35.+.06*(720-ticks))
            if ticks > 2:
                z["g2_applied"][0, 1] = 0.
                with self.assertRaisesRegex(ValueError, "substep"):
                    episode(z, actor, critic, registered_impact=case)
            else:
                z["g2_applied"] = np.ones((1, 5, 6))
                with self.assertRaisesRegex(ValueError, "before registered"):
                    training_prefix(case, z)
