"""Pre-register Go2 v2 motion gates from physical inputs, never measured outcomes."""
from dataclasses import dataclass, replace


@dataclass(frozen=True)
class Criteria:
    name: str
    tail: int
    hold: int
    tilt: int
    tolerance: int

    def stand(self, mask, release=0):
        if len(mask) != self.tail or any(type(x) is not bool for x in mask):
            raise ValueError("incomplete v2 Stand evidence")
        run = 0
        first = confirmed = revoked = None
        for tick, ready in enumerate(mask, 1):
            run = run + 1 if ready else 0
            if ready and first is None:
                first = tick
            if run == 5 and confirmed is None:
                confirmed = tick
            if not ready and confirmed is not None and revoked is None:
                revoked = tick
        errors = []
        if revoked is not None:
            errors.append((release + revoked, "stand_revoked"))
        if run < self.hold:
            start = self.tail - self.hold
            errors.append((release + mask.index(False, start) + 1, "home" + str(self.hold)))
        return dict(first_stand=first, confirmed_tick=confirmed, final_hold=run,
                    stable_tick=self.tail-run+1 if run else None), errors

    def restart(self, mask, release):
        """Evaluate the scheduled 220-tick pause before a full re-entry.

        A random final stop still needs 300 observations. No padding may
        stand in for the last 80 ticks. This method is for mid-route use only.
        """
        if len(mask)!=220:
            raise ValueError("missing scheduled restart evidence")
        return replace(self,tail=220).stand(mask,release)

    def safe(self, mask, peak):
        return len(mask) == self.tail and 0 <= peak <= self.tilt and not self.stand(mask)[1]


FLAT = Criteria("flat", 220, 80, 10, 10)
RANDOM = Criteria("random", 300, 100, 15, 15)


def criteria(case):
    if (case.get("suite") == "R" or case.get("group") == "R"
            or case.get("pose") == "capture" or case.get("r_home")):
        raise ValueError("precision tasks require the original gates")
    surface = case.get("gen2_surface")
    changed = ((surface is not None and (surface["before"] != .8 or surface["after"] != .8))
               or any(e["type"] in ("push","boundary") for e in case.get("events", ()))
               or case.get("pose", "home") != "home" or case.get("mu", 1.) != 1.
               or any(case.get(k) for k in ("dynamic", "push", "gen2_impacts", "physical", "terrain",
                                             "payload", "gen2_carry", "slope", "rough")))
    return RANDOM if changed else FLAT


def registered(case):
    return dict(case, tail=criteria(case).tail)


def frozen_rules(freeze, item):
    """Version comes only from the sealed manifest, not an individual result."""
    version = freeze.get("criteria_version", 1)
    if type(version) is not int or version not in (1, 2):
        raise ValueError("unknown motion criteria")
    c = item["condition"]
    if (version == 1 or item.get("split") == "G" or item.get("group") == "R"
            or c.get("suite") == "R" or c.get("group") == "R"
            or c.get("r_home") or c.get("pose") == "capture"):
        return None
    return criteria(c)


def frozen_tail(freeze, item):
    rules = frozen_rules(freeze, item)
    return rules.tail if rules else 220
