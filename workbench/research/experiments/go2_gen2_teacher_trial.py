"""MPPI-only diagnostic for the eight public training clocks.

The D2 worker still forbids the solver. Its unbound input is a physical
reference, never submitted as a trial. This module does not dispatch jobs,
train, grant solver ownership to D2, or assign a promotion verdict.
"""
from contextlib import contextmanager
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from xml.etree import ElementTree

import numpy as np

if __package__:
    from . import go2_gen2_deadline_training_eval as reference
    from .go2_gen2_deadline_contract import digest
else:
    import go2_gen2_phase_worker as reference
    from go2_gen2_deadline_contract import digest


PLAN = "4ef3368cf59fc6e9eb86928cfcb964e3bf416f3623a6864f233e175bb4e3bbb2"
WARM, END = 180, 860


@dataclass(frozen=True)
class Trial:
    case: dict
    donor: dict
    arm: np.ndarray
    command: np.ndarray
    record: dict


def _hash(values):
    return sha256(np.asarray(values, dtype="<f8").tobytes()).hexdigest()


def materialize(row, manifest, seed):
    """Check the parent, trajectory and actual clocks before building a scene."""
    info = dict(manifest)
    if (info.pop("sha256", None) != PLAN or digest(info) != PLAN
            or type(seed) is not int or seed not in (226101, 226102)):
        raise ValueError("unregistered teacher input or solver seed")
    matches = [r for r in info["records"] if r["d2_sha256"] == digest(row)]
    if len(matches) != 1:
        raise ValueError("not a registered teacher prototype")
    item, = matches
    donor = reference.original(row)
    arm = reference._targets(donor)
    home = reference.carry.validate(donor)
    u = np.zeros((END+1, 3))
    for start, velocity in item["clock"]:
        u[start:] = velocity
    if (arm.ndim != 2 or arm.shape[1] != 4 or len(arm) > END
            or not np.array_equal(arm[0], home) or not np.array_equal(arm[-1], home)
            or _hash(arm[np.minimum(np.arange(END), len(arm)-1)]) != item["arm_sha256"]
            or _hash(u[:-1]) != item["command_sha256"]
            or row["gen2_probe"]["pulse_tick"] is not None or row["gen2_probe"]["trace_substeps"]
            or row["gen2_dynamic_support"] != "carriage" or row["scene"] != item["scene"]):
        raise ValueError("changed physical clock")
    # Carry only common physical inputs and score metadata. In particular
    # no actor, D2 stop, action scaling or training instructions are copied.
    case = {k: row[k] for k in (
        "scene", "n", "tail", "key", "switch", "domain", "dynamic", "gen2_restart",
        "arm_certificate", "arm_diagnostics", "gen2_dynamic_support", "gen2_surface",
        "gen2_carry", "gen2_probe", "release_arm_servo", "gen2_first")}
    case.update(name=f"{item['name']}--A-{seed}", path="A", seed=seed, boot=False,
                group="teacher", split="train", settle=WARM, promote=False, teacher_plan=PLAN,
                teacher_prototype=item["d2_sha256"], teacher_arm=item["arm_sha256"])
    arm.setflags(write=False)
    u.setflags(write=False)
    return Trial(case, donor, arm, u, item)


def _mass(xml):
    return sum(float(m.attrib["value"]) for m in
               ElementTree.fromstring(xml).findall("link/inertial/mass"))


@contextmanager
def assembly(ab, trial, parent):
    """Apply the signed payload once to a disposable ZED Mini assembly."""
    cfg = reference.carry.common_plant([trial.donor])
    expected = cfg["expected"]
    origin, stamp = ab.MODEL, ab.URDF_HASH
    raw = (origin/"robot.physics.urdf").read_bytes()
    xml = reference.carry.check_xml(raw, cfg)
    if (sha256(raw).hexdigest() != stamp or expected["model_sha256"] != trial.record["model"]
            or sha256(xml).hexdigest() != trial.record["model"]
            or abs(_mass(xml)-_mass(raw)-trial.record["kg"]) > 1.e-9
            or abs(_mass(xml)-expected["zero_pose"]["mass_kg"]) > 1.e-9):
        raise ValueError("unexpected MPPI physical assembly")
    with TemporaryDirectory(dir=parent, prefix="teacher-") as tmp:
        private = Path(tmp)/"assembly"
        shutil.copytree(origin, private)
        (private/"robot.physics.urdf").write_bytes(xml)
        try:
            ab.MODEL, ab.URDF_HASH = private, trial.record["model"]
            yield
        finally:
            ab.MODEL, ab.URDF_HASH = origin, stamp


def settle(scene, mpc, gait, mover, stand, support, held, home, audit, trim, inputs):
    """Same position controller, moving-arm support and 120 measured trim rows as D2."""
    neutral = stand.target.copy()
    warm = []
    held.capture(-WARM)
    for k in range(WARM):
        support.apply(mover, home)
        stand.set_planar_velocity(0., 0., 0.)
        audit.begin(k-WARM)
        if k >= 60:
            sample = gait.sample()
            stand.target = neutral+trim.apply(sample)
        try:
            stand.step()
        finally:
            stand.target = neutral
        if audit.writes != 1 or audit.kind != "position" or audit.controller_calls or any(audit.counts.values()):
            raise ValueError("unexpected writer or solver during independent stand")
        if k >= 60:
            warm.append(np.r_[inputs(sample), audit.output])
        scene.step()
        held.capture(k+1-WARM)
        mpc.capture_physics_contacts()
        gait.capture_loads()
        mover.reapply_last_kinematic_pose()
    return np.asarray(warm), audit.output.copy()


def _observation(k, s, controller, ready, u):
    return np.r_[k, s.pos[0], np.rad2deg(s.rpy[0]), int(controller._walking_recovery),
                 int(controller._brake_step is not None), ready, s.loads[0], s.world_velocity[0],
                 s.omega[0], s.q[0], s.dq[0], s.feet.reshape(-1), u]


def _fault(mpc, state, airborne):
    if mpc.fault_reason:
        return str(mpc.fault_reason)
    if airborne >= 10:
        return "lost_support"
    if state.pos[0,2] < .20 or np.abs(state.rpy[0,:2]).max() > .55:
        return "body_envelope"
    return ""


def _json(data):
    return json.dumps(data, sort_keys=True, allow_nan=False)


def _motion(ab, built, trial, gait, mover, support, held, domain, material, probe, audit, teacher):
    scene, robot, _, names, arms, mpc, _ = built
    c = mpc._controller
    knee_ids = [robot.get_link(leg+"_calf").idx_local for leg in ("FL", "FR", "RL", "RR")]
    rows, stages, knees, writes, sources, motors, arm_log = [], [], [], [], [], [], []
    airborne = 0
    for k, u in enumerate(trial.command):
        support.step(mover, k, domain.arm(k), domain.arm_velocity(k))
        knees.append(ab.array(robot.get_links_pos(links_idx_local=knee_ids)).reshape(4,3)[:,2].copy())
        s = gait.sample()
        domain.observe(k, s)
        stages.append(mpc.locomotion_stage)
        rows.append(_observation(k, s, c, domain.stand(s, gait), u))
        airborne = airborne+1 if np.sum(s.loads) < 1 else 0
        fault = _fault(mpc, s, airborne)
        if fault or k == END:
            break
        audit.begin(k)
        teacher.begin(k)
        mpc.set_planar_velocity(*u)
        mpc.step()
        teacher.record(audit)
        writes.append(np.r_[audit.writes, audit.kind == "position", list(audit.counts.values()), audit.output])
        sources.append(audit.record())
        motors.append(np.r_[c._tau_raw, c._tau_limited, c._tau_lim])
        domain.before_step(k, s)
        material.before(k, s)
        moving = mover._ideal_step_start is not None
        probe.kernels.append([k, int(moving), int(hasattr(probe.rigid, "stage_prescribed"))])
        if moving:
            mover.step_moving_ideal_arm(scene, {})
        else:
            scene.step()
        held.capture(k+1)
        probe.after(k)
        material.after(k)
        domain.after_step(k)
        arm_log.append(np.stack([ab.array(fn(dofs_idx_local=arms)).copy() for fn in
                                 (robot.get_dofs_velocity, robot.get_dofs_control_force,
                                  robot.get_dofs_force)]))
        mpc.capture_physics_contacts()
        gait.capture_loads()
        mover.reapply_last_kinematic_pose()
    if len(rows) != len(writes)+1 or len(writes) > END:
        raise ValueError("missing terminal teacher sample")
    return dict(rows=np.asarray(rows), fault=fault, stages=np.asarray(stages),
                knee_z=np.asarray(knees), arm_log=np.asarray(arm_log).reshape(-1,3,len(arms)),
                links=[link.name for link in robot.links], arm_joint_names=names,
                motor=np.asarray(motors).reshape(-1,36),
                write=np.asarray(writes).reshape(-1,19), source=np.asarray(sources).reshape(-1,7),
                **teacher.export(), **material.export(), **probe.export(), **domain.export(),
                **support.export(), **held.export(support.info))


def diagnostic(ab, row, manifest, seed, parent):
    """One fresh process per MPPI trial in the isolated 1206 source bundle."""
    import go2_compound_trial as compound
    from go2_compound_domains import Domain
    from go2_gen2_physics import WrenchTrace
    from go2_gen2_stance_load import StanceLoad
    from go2_gen2_stand_trim import StandTrim, inputs
    from go2_gen2_surface import SurfaceTrace
    from go2_gen2_teacher_audit import TeacherAudit
    import go2_gen2_teacher_plant as plant
    from go2_gen2_walk_support import MovingSupport
    from elesim_sim.robot.go2.home_gait.controller import HomeGait

    trial = materialize(row, manifest, seed)
    home = trial.arm[0].copy()
    with assembly(ab, trial, parent):
        built = plant.build(ab)
        scene, robot, legs, names, arms, mpc, _ = built
        compound.ab = ab
        gait = HomeGait(robot, ab.trial_floor, np.asarray(legs)[ab.LEG_ORDER].tolist())
        if list(mpc._leg_dof_idxs) != gait.indices:
            raise ValueError("leg order differs between observer and MPPI")
        gait.clear()
        audit = compound.Audit(robot, legs, mpc._controller)
        stand, mu, mover = plant.reset(ab, built, home)
        audit.reset()
        held = reference.carry.HeldTrace(ab, robot, arms, trial.donor)
        domain = Domain(trial.case, built, ab)
        if domain.sensor.delay or domain.sensor.noise is not None or domain.push:
            raise ValueError("unexpected unpaired perturbation")
        domain.probe_path = trial.arm
        support = MovingSupport(ab, robot, arms, names, "carriage", trial.arm, home)
        probe = WrenchTrace(scene, robot, ab, False)
        trim = StanceLoad(StandTrim(gait.ref))
        warm, goal = settle(scene, mpc, gait, mover, stand, support, held, home, audit, trim, inputs)
        solver = plant.adopt(ab, built, stand, goal, seed)
        if audit.controller_calls or any(audit.counts.values()):
            raise ValueError("solver ran before MPPI control started")
        # SurfaceTrace validates the registered D2 material description.
        # The writer and the trial owner in the output are always A.
        material = SurfaceTrace(row, robot, ab.trial_floor, mu)
        initial = dict(arm0=ab.array(robot.get_dofs_position(dofs_idx_local=arms)).copy(),
                       arm_dq0=ab.array(robot.get_dofs_velocity(dofs_idx_local=arms)).copy(),
                       prep=list(audit.counts.values()), trim_warm=warm, stand=stand.target.copy(),
                       teacher_initial_goal=goal, case=_json(trial.case), solver_meta=_json(solver),
                       teacher_record=_json(trial.record), boot=False, mu=mu)
        audit.reset()
        teacher = TeacherAudit(mpc._controller)
        result = _motion(ab, built, trial, gait, mover, support, held, domain, material, probe,
                         audit, teacher)
        return dict(**initial, **result)
