"""Development counterfactual only. Retain the original logit and record the intervention."""
if __package__:
    from .go2_robust_brake_wrench import WrenchPolicy, SCALE
else:
    from go2_robust_brake_wrench import WrenchPolicy, SCALE


class BrakeProbe(WrenchPolicy):
    def choose(self,k,ch,f):
        index,gain=super().choose(k,ch,f)
        if ch!=3:
            return index,gain
        choice=self.choices[index]
        if choice[3]>0 or choice[4]!=1.:
            raise ValueError('expected a deterministic inactive brake')
        choice[2]=1.
        return index,SCALE[ch]
