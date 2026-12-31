"""Gen2 D2 terrain for a staged 100 Hz research worker.

The E3 entry point retains its original admission rules.  Each process here
builds one immutable collision grid.  Friction remains sampled at the measured
foot centre before actuation, and the solver's manifold is read after the step.
"""
import numpy as np

if __package__:
    from .go2_gen2_surface import surface
    from .go2_robust_terrain import Course, TerrainRun, _numpy, _query, require, terrain_height
else:
    from go2_gen2_surface import surface
    from go2_robust_terrain import Course, TerrainRun, _numpy, _query, require, terrain_height


def profile(kind, axis, strength, *, start=.40, ease=.25, core=2., period=.60):
    """Strength is grade in degrees, or the peak ripple amplitude in mm."""
    require(kind in ("climb", "descent", "undulation") and axis in ("W", "A", "S", "D"),
            "unknown mixed terrain")
    require(all(type(x) in (float, int) and np.isfinite(x)
                for x in (strength, start, ease, core, period)), "nonfinite terrain geometry")
    require(.35 <= start <= 1. and .15 <= ease <= .5 and .4 <= core <= 4.,
            "unsafe terrain margins")
    t = dict(kind=kind, axis=axis, start_m=start, ease_m=ease, core_m=core,
             core_window_m=[start+ease, start+ease+core], exit_m=start+2*ease+core,
             grid_m=.025, frame="start")
    if kind == "undulation":
        require(5. <= strength <= 10. and .4 <= period <= .8 and core >= period,
                "unregistered undulation")
        t.update(amplitude_mm=strength, period_m=period)
    else:
        require(1. <= strength <= 2. and period == .60, "unregistered grade")
        t.update(slope_deg=strength if kind == "climb" else -strength)
    t["end_height_m"] = terrain_height(t, t["exit_m"], 0.)
    return t


def checked(case):
    surface(case)
    t = case.get("gen2_terrain")
    require(isinstance(t, dict) and case.get("boot", True) is True,
            "missing independent mixed terrain")
    try:
        strength = t["amplitude_mm"] if t["kind"] == "undulation" else abs(t["slope_deg"])
        expected = profile(t["kind"], t["axis"], strength, start=t["start_m"],
                           ease=t["ease_m"], core=t["core_m"], period=t.get("period_m", .60))
    except (KeyError, TypeError) as exc:
        raise ValueError("invalid mixed terrain specification") from exc
    require(expected == t, "changed mixed terrain geometry")
    if "domain" in case:
        require(case["domain"] == "gen2-arm" and case.get("dynamic") is True
                and "gen2_probe" in case, "unregistered moving terrain arm")
    else:
        require(case.get("gen2_ideal") is True and not case.get("dynamic")
                and not any(k in case for k in ("gen2_impacts", "gen2_probe", "gen2_carry")),
                "unregistered unloaded terrain path")
    return expected


class MixedRun(TerrainRun):
    def reset(self, ref):
        super().reset(ref)
        self.contacts = []
        self.knees = []
        self.steps = 0

    def knee_sample(self, k, p):
        # The caller already reads the four calf origins for knee_z. Preserve
        # their matching XY here so no extra GPU query enters motor timing.
        require(k == len(self.knees), "missing mixed knee observation")
        self.knees.append(np.asarray(p).reshape(4, 3).copy())

    def capture(self, k, robot, trace):
        require(trace is not None and k == self.steps and len(trace.force) == len(trace.material) == k+1,
                "terrain requires paired pre-step material and post-step reaction")
        c = robot.get_contacts(with_entity=self.floor, is_padded=True)
        valid = _numpy(c["valid_mask"]).reshape(-1).astype(bool)
        a = _numpy(c["link_a"]).reshape(-1)[valid]
        b = _numpy(c["link_b"]).reshape(-1)[valid]
        xyz = _numpy(c["position"]).reshape(-1, 3)[valid]
        force = _numpy(c["force_a"]).reshape(-1, 3)[valid]
        for i, foot in enumerate(trace.links):
            for j in np.flatnonzero((a == foot.idx) | (b == foot.idx)):
                reaction = force[j] if a[j] == foot.idx else -force[j]
                self.contacts.append((k, i, *xyz[j], *reaction, trace.material[k][i]))
        self.steps += 1

    def export(self):
        require(len(self.positions) == len(self.knees) == self.steps+1, "missing terrain contact tick")
        out = super().export()
        rows = np.asarray(self.contacts, dtype=float).reshape(-1, 9)
        ground = _query(self.floor, rows[:, 2:4]) if len(rows) else np.empty(0)
        knees = np.stack(self.knees)
        out.update(terrain_contacts=rows, terrain_contact_ground=ground,
                   terrain_knee_world=knees, terrain_knee_ground=_query(self.floor, knees[:, :, :2]))
        return out


def setup(ab, plan, boot):
    require(boot and plan, "independent terrain boot required")
    t = checked(plan[0])
    require(all(checked(c) == t for c in plan), "one immutable Gen2 terrain per process")
    run = MixedRun(ab, Course(t))
    ab.build_plant = run.build_plant
    return run


def overlay(source):
    """Patch a *staging copy* of the registered diag961 trial, failing on drift."""
    def once(before, after):
        nonlocal source
        if source.count(before) != 1:
            raise ValueError("unexpected mixed worker anchor: " + before)
        source = source.replace(before, after)

    once("    if any(c.get('suite')=='E3' for c in plan):", """    if any('gen2_terrain' in c for c in plan):
        from go2_gen2_mixed_terrain import setup
        terrain=setup(ab,plan,args.boot)
    elif any(c.get('suite')=='E3' for c in plan):""")
    once("            sensed=terrain.observation(s)",
         "            sensed=terrain.observation(domain.observe(k,s) if domain else s)")
    once("            knees.append(p.reshape(4,3)[:,2].copy())", """            knees.append(p.reshape(4,3)[:,2].copy())
            if hasattr(terrain, 'knee_sample'):
                terrain.knee_sample(k,p)""")
    once("        if domain:\n            domain.after_step(k)", """        if hasattr(terrain, 'capture'):
            terrain.capture(k,robot,surface_trace)
        if domain:
            domain.after_step(k)""")
    once("    physics_probe = None", """    physics_probe = None
    if 'gen2_impacts' in case and ('gen2_probe' not in case or path != 'D2'):
        raise ValueError('missing registered D2 arm for mixed impact')""")
    once("        physics_probe = Probe(case, scene, robot, ab)", """        if 'gen2_impacts' in case:
            from go2_gen2_impact_trace import ImpactTrace
            physics_probe = ImpactTrace(case['gen2_impacts'], case, stop_tick, scene, robot, ab)
        else:
            physics_probe = Probe(case, scene, robot, ab)""")
    # Arm and payload validation see the registered case before redaction.
    # SurfaceTrace needs its boundary for pre-step updates, never the actor.
    once("    cmd = np.array(case.get('cmd',command(case['key'])),dtype=float)", """    registered_case = case
    case = {k:v for k,v in case.items() if k not in ('gen2_impacts','gen2_terrain','gen2_surface')}
    cmd = np.array(case.get('cmd',command(case['key'])),dtype=float)""")
    once("    name=case['name']", """    case=registered_case
    name=case['name']""")
    return source
