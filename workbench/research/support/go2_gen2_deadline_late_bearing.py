"""Public flat-ground experiment on the first late hind landing of each stop."""
from hashlib import sha256
from pathlib import Path

import numpy as np


STUDIES = {"late-m2impact": 32, "late-m2": 16}
LIMIT = .010
DECAY = .20
EPS = 1.e-12


class LateBearing:
    """One instance per finish. The stock controller still owns contact and XY."""

    def __init__(self):
        self.seen = set()
        self.pending = {}

    def apply(self, brake, sample, previous, active, delta, adjust):
        # Consume even an on-time contact or one already protected by the
        # original paired hind blend. A missed second reading cannot rearm it.
        toe = brake.leg
        first = None
        if toe in (2, 3) and toe not in self.seen and brake.bearing == 1:
            self.seen.add(toe)
            if brake.step > brake.swing_ticks and sample.loads[0, toe] > 5.:
                first = toe
                self.pending[toe] = (brake.step, brake.swing_ticks, previous[toe])

        rows = []
        out = adjust
        for leg in sorted(self.pending):
            step, swing, weight = self.pending.pop(leg)
            load = sample.loads[0, leg]
            if load <= 5. or leg not in active:
                continue
            # A second confirmation can start another swing immediately.
            # Carry only the delayed vertical decay into the new support set.
            floor = brake.floor_weight[leg]
            vertical = weight if first == leg else max(floor, weight - DECAY)
            if vertical <= floor + EPS:
                continue
            up = sample.rot[0].apply([0., 0., 1.])
            amount = min(LIMIT, (vertical - floor) * float(-delta[leg] @ up))
            if amount <= EPS:
                continue
            self.pending[leg] = (step, swing, vertical)
            if out is adjust:
                out = adjust.copy()
            out[active.index(leg)] -= amount * up
            rows.append([leg, int(first == leg), step, swing, load,
                         previous[leg], floor, vertical, amount])
        return out, rows


def correct(brake, sample, previous, active, delta, adjust):
    if not hasattr(brake, "cts_late_state"):
        brake.cts_late_state = LateBearing()
    result, rows = brake.cts_late_state.apply(brake, sample, previous, active, delta, adjust)
    if rows:
        brake.cts_late_rows = rows
    return result


def _check(case, config):
    study, scenes, _ = config
    if (study not in STUDIES or len(scenes) != STUDIES[study]
            or case.get("split") != "screen" or case.get("scene") not in scenes
            or "gen2_terrain" in case or (study == "late-m2" and "gen2_impacts" in case)):
        raise ValueError("unregistered late bearing case")


def overlay(expected, entries, config):
    from . import go2_gen2_deadline_rear_floor as floor
    from . import go2_gen2_deadline_release_window as release

    _, scenes, source = config
    pairs = set()
    for case in entries:
        _check(case, config)
        pairs.add((case["scene"], case.get("ablate")))
    if (not scenes or len(entries) != 2 * len(scenes)
            or pairs != {(scene, role) for scene in scenes for role in (None, "off")}):
        raise ValueError("expected paired public actor and off")

    files = expected.copy()
    landing, trial = "go2_compound_finish.py", "go2_compound_trial.py"
    if landing not in files:
        files[landing] = source.read_bytes()
    if sha256(files[landing]).hexdigest() != floor.PHYSICAL_FINISH:
        raise ValueError("changed physical finish")
    if any(name in files for name in (Path(__file__).name, "go2_gen2_deadline_transfer.py",
                                      "go2_gen2_deadline_taper.py")):
        raise ValueError("mixed brake intervention")
    files[Path(__file__).name] = Path(__file__).read_bytes()
    release.check_namespace(files[landing].decode(), {"cts_late_probe"})
    release.check_namespace(files[trial].decode(), {"cts_late_log", "LateFinish"})
    # Insert after the stock FloorReturn so its scale and rebound logic
    # never see the delayed component. Both targets get the same shift.
    for key, old, new in (
        (landing, "            now[active] += adjust",
         """            import go2_gen2_deadline_late_bearing as cts_late_probe
            adjust = cts_late_probe.correct(self, s, previous_weight, active, delta, adjust)
            now[active] += adjust"""),
        (trial, "    roll_log=[]", """    roll_log=[]
    from go2_compound_finish import LoadedFinish as LateFinish
    if "go2_gen2_deadline_late_bearing" not in LateFinish._place.__code__.co_names:
        raise ValueError("missing late bearing hook")
    cts_late_log=[]"""),
        (trial, "            landing = finish.command(sensed,tau) if finish and age>=24 else None",
         """            landing = finish.command(sensed,tau) if finish and age>=24 else None
            if finish is not None and hasattr(finish, "cts_late_rows"):
                cts_late_log.extend([k, *row] for row in finish.cts_late_rows)
                del finish.cts_late_rows"""),
        (trial, "    if replay:\n        evidence.update(replay.finish())",
         """    evidence["cts_late_bearing"] = np.asarray(cts_late_log, dtype=float).reshape(-1,10)
    if replay:
        evidence.update(replay.finish())"""),
    ):
        text = files[key].decode()
        if text.count(old) != 1:
            raise ValueError("changed late bearing interface")
        text = text.replace(old, new)
        compile(text, key, "exec")
        files[key] = text.encode()
    return files


def worker_sources(template, pins, rows, config):
    from . import go2_gen2_deadline_training_protected as registry
    return overlay(registry._frozen_sources(template, pins), rows, config)


def verify(case, z, config):
    """Audit positive shifts in tick/leg order against the delivered sensor clock."""
    _check(case, config)
    rows, phases = z["cts_late_bearing"], z["robust_phase"]
    obs, targets = z["robust_feedback"], z["robust_targets"]
    n = len(phases)
    if (not n or phases.shape != (n,) or targets.shape != (n, 50) or obs.shape != (n, 52)
            or rows.ndim != 2 or rows.shape[1] != 10 or not np.isfinite(rows).all()
            or np.any(rows[:, :5] % 1) or not np.array_equal(targets[:, 0], np.arange(n))):
        raise ValueError("invalid late bearing trace")
    prior = {}
    last = (-1, -1)
    for row in rows:
        tick, leg, first, step, swing = map(int, row[:5])
        load, previous, floor, vertical, amount = row[5:]
        if (not 0 <= tick < n or leg not in (2, 3) or (tick, leg) <= last
                or first not in (0, 1) or not step > swing > 0
                or targets[tick, 1] != 1 or load <= 5. or load != obs[tick, 12+leg]
                or not 0 <= previous <= 1 or not 0 <= floor < vertical <= 1
                or floor < previous - DECAY - EPS or vertical > floor + DECAY + EPS
                or not EPS < amount <= LIMIT
                or amount > (vertical-floor) * .05 * np.sqrt(3.) + EPS):
            raise ValueError("invalid late bearing correction")
        old = prior.get(leg)
        if first:
            if (phases[tick] != ("place_RL" if leg == 2 else "place_RR")
                    or vertical != previous
                    or (old is not None and not (phases[int(old[0])+1:tick] == "walk").any())):
                raise ValueError("invalid late bearing onset")
        elif (old is None or tick != old[0]+1 or step != old[3] or swing != old[4]
              or previous != old[7] or abs(vertical - (old[8]-DECAY)) > EPS):
            raise ValueError("invalid late bearing decay")
        last = tick, leg
        prior[leg] = row


def score(case, z, config, stand):
    from ..analysis import go2_gen2_deadline_bare as bare
    verify(case, z, config)
    return bare.score(case, z, stand)
