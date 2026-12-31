"""Require sustained load after a cancelled diagonal forefoot launch."""
if __package__:
    from .go2_robust_routes import LandingLoads
else:
    from go2_robust_routes import LandingLoads


class VetoRetry(LandingLoads):
    retry_leg = None

    def allow(self, done, leg, step):
        approved = super().allow(done, leg, step)
        if not done or step > 1:
            self.retry_leg = None
            return approved
        if leg not in (0, 1) or done != [3-leg]:
            self.retry_leg = None
            return approved
        if step == 1:
            self.retry_leg = None if approved else leg
        elif approved and self.retry_leg == leg and (
                self.prior[3-leg] <= 5. or self.stamp != self.prior_stamp + 1):
            # Step zero normally tolerates an impact sample. On a retry
            # refuse it without disturbing the original step-one veto.
            row = self.log[-1]
            self.log[-1] = (*row[:7], 0, *row[8:])
            return False
        return approved
