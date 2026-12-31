"""Permit one later deceleration decision using the existing actor and its sensors."""
if __package__:
    from .go2_robust_context import ContextPolicy
else:
    from go2_robust_context import ContextPolicy


class RecheckPolicy(ContextPolicy):
    def reset(self):
        super().reset()
        self.rechecked = False

    def step(self, k, s, u, phase, reference):
        if phase == 'walk':
            self.rechecked = False
        if (phase == 'decel' and self.released is not None and k % 2 == 0
                and k-self.released >= 12 and not self.rechecked):
            self.options.pop(3, None)
            self.rechecked = True
        return super().step(k, s, u, phase, reference)
