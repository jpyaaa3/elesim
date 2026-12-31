"""CPU Torch integration checks runnable with unittest; no physics or PPO updates."""
import importlib.util
import unittest
import numpy as np

from workbench.tests.research.experiments.hug_cpu_env import reverse_env


@unittest.skipUnless(importlib.util.find_spec('torch') and importlib.util.find_spec('tensordict'),'Torch/tensordict unavailable')
class AdapterTests(unittest.TestCase):
    def test_reset_preserves_snapshot_velocity_object_and_measured_reward_baseline(self):
        import torch
        env=reverse_env();env.set_mode('fixed',2);env.reset(torch.tensor([1,3]))
        self.assertTrue(torch.all(env.core.pose[[1,3]]==2.25))
        self.assertTrue(torch.all(env.core.velocity[[1,3]]==2.75))
        self.assertTrue(torch.all(env.core.object_pos[[1,3]]==2.5))
        self.assertTrue(torch.all(env.core.pose[[0,2]]==0))
        self.assertTrue(torch.all(env.core.ledger_pose==2.25))

    def test_success_is_counted_before_reset_and_evaluation_cannot_advance(self):
        import torch
        env=reverse_env();env.reset();env.step(torch.zeros((4,4)))
        self.assertEqual(env.schedule.frontier,1)
        self.assertFalse(env.core.success.any())
        env.set_mode('nominal-home');env.step(torch.zeros((4,4)))
        self.assertEqual(env.schedule.frontier,1)
        self.assertTrue(np.all(env.bins==-1))

    def test_real_runner_constructs_actor_and_value_network_without_learning(self):
        if importlib.util.find_spec('rsl_rl') is None:self.skipTest('rsl_rl unavailable')
        from workbench.research.experiments.hug_c.experiment import runner
        env=reverse_env();env.reset();learner=runner(env,None)
        actor=learner.alg.get_policy();before=[p.detach().clone() for p in actor.parameters()]
        action=actor(env.get_observations())
        self.assertEqual(tuple(action.shape),(4,4))
        for a,b in zip(before,actor.parameters()):self.assertTrue(a.equal(b))

    def test_historical_wrong_face_prevents_curriculum_promotion(self):
        import torch
        env=reverse_env();env.reset();original=env.core.step
        def touch_wrong(actions):
            env.core.macro_wrong[:]=1
            return env.get_observations(),torch.zeros(4),torch.zeros(4,dtype=torch.bool),{'log':{}}
        env.core.step=touch_wrong;env.step(torch.zeros((4,4)))
        env.core.macro_wrong.zero_();env.core.step=original
        env.step(torch.zeros((4,4)));self.assertEqual(env.schedule.frontier,0)

    def test_real_checkpoint_pairs_curriculum_without_optimizer_updates(self):
        if importlib.util.find_spec('rsl_rl') is None:self.skipTest('rsl_rl unavailable')
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from workbench.research.experiments.hug_c.experiment import runner
        from workbench.research.experiments.hug_reverse_rl.experiment import bind_checkpoint,resume
        env=reverse_env();env.reset();learner=runner(env,None)
        plan=dict(source_sha256='test-source',reference_path_sha256='test-path')
        before=[p.detach().clone() for p in learner.alg.get_policy().parameters()]
        with TemporaryDirectory() as directory:
            path=Path(directory)/'model.pt';bind_checkpoint(learner,env,plan);learner.save(str(path))
            self.assertTrue(Path(str(path)+'.curriculum.json').is_file())
            resume(learner,env,plan,path)
        for a,b in zip(before,learner.alg.get_policy().parameters()):self.assertTrue(a.equal(b))


if __name__=='__main__':unittest.main()
