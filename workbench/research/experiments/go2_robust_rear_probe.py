"""Single-pulse hind damping diagnosis on already exposed training states."""
import numpy as np

if __package__:
    from .go2_robust_context import ContextPolicy
    from .go2_robust_rear_damping import RearDamping
else:
    from go2_robust_context import ContextPolicy
    from go2_robust_rear_damping import RearDamping


class RearProbe(ContextPolicy):
    def __init__(self, case):
        if (case.get("split")!="train" or "train_block" in case or not case.get("boot")
                or case["robust"]["mode"]!="context" or case.get("ablate")
                or type(case["rear_probe"]) is not bool):
            raise ValueError("Expected an exposed unregistered motor probe")
        super().__init__(case["robust"])
        self.probe = RearDamping()
        self.active = case["rear_probe"]
        self.original = []

    def step(self, k, s, u, phase, reference):
        action = super().step(k,s,u,phase,reference)
        delta = self.probe.step(k,s,u,phase,self.clocks[-1])
        if action is None:
            return None
        self.original.append(action.copy())
        return action + delta if self.active else action

    def export(self):
        return dict(**super().export(), **self.probe.export(),
                    rear_base=np.asarray(self.original).reshape(-1,12))
