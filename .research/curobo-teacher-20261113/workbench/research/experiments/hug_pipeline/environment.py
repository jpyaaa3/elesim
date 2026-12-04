"""Direct reverse-state curriculum with free PPO actions and lift smoothing."""
from workbench.research.experiments.hug_home_rl.environment import HomeEnv
from workbench.research.experiments.hug_reverse_rl.bank import ResetBank


class ReverseHomeEnv(HomeEnv):
    reset_bank_class = ResetBank

    def metadata(self):
        result=super().metadata()
        result.pop('forward_reference_sha256',None)
        result.update(reverse_reference_sha256=self.plan['reference_path_sha256'],
                      scripted_episode_actions=False)
        return result
