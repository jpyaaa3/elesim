"""Compare D100 #179 replays in a free-base CPU Genesis scene, with no command transport.

Run as python3 -m workbench.research.debug.hug_camera_mount <variant>.
These are diagnostic candidates only. Never use them to qualify a Robot capture.
"""
import argparse
import json

import numpy as np

from elesim_pilot.robot_hug import HugModel, bind_robot_d100, robot_d100_commands
from elesim_protocol import SimQ
from elesim_sim.simulation.hold_evaluation import HoldEvaluation
from workbench.tests.system.hug_sim_scene import ROOT, fixture, joint_row, setup


def candidate(variant):
    model = HugModel(ROOT / "payload/data/policies/hug-d100")
    bind_robot_d100(model)
    row = model.capture_solution([-102., 195.5], 1.)
    if row["point"] != 179:
        raise ValueError("Expected capture 179")
    q = robot_d100_commands(model, row)
    step = np.array(model.meta["max_step"])
    if variant != "original":
        q[:, 1] *= -1
    if variant == "entry":
        # Keep the original departure from Home. Blend into the inverted wrap.
        q[206:, 2:] *= -1
        q[:206, 1] *= -1
        q[205:499, 1:] = np.linspace(q[205, 1:], q[498, 1:], 294)
    elif variant == "flip":
        # Limit the first stroke from the unchanged Home to the original slew.
        home = np.asarray(model.meta["home"][2:])
        reach = np.arange(len(q))[:, None] * step[2:]
        q[:, 2:] = np.clip(-q[:, 2:], home - reach, home + reach)
    if not np.all(abs(np.diff(q, axis=0)) <= step + 1e-7):
        raise ValueError("Hug slew limit exceeded")
    return q


def upper_179_commands():
    """Reproduce upper-179.npz at 100 Hz from the original #179 anchors."""
    q = candidate("entry")
    # Finish wrapping at +90 degrees and settle for five seconds.
    q[500:, 1] = np.minimum(q[500, 1] + .009 * np.arange(len(q)-500), np.pi/2)
    wrap = np.vstack((q[:806], np.tile(q[805], (500, 1))))
    # Lift in the positive direction for three seconds, then hold for six.
    lift = np.tile(wrap[-1], (900, 1))
    lift[:, 1] = np.pi
    lift[:300, 1] = np.pi - np.pi/4 * (1 + np.cos(np.pi * np.arange(1, 301)/300))
    return np.vstack((wrap, lift))


def run(variant):
    path = upper_179_commands() if variant == "upper" else candidate(variant)
    _, bundle, profile = setup()
    sim, obj, target, dt, _ = fixture(bundle, profile)
    if variant == "mirror":
        target[1] *= -1
        obj.set_pos(np.array(target))
        obj.zero_all_dofs_velocity()
    mover = sim.mover
    sim.go2.hold_for_hug()
    mover.begin_hug()
    evaluation = HoldEvaluation()
    evaluation.reset(variant)
    for tick, row in enumerate(path):
        sim.apply_sim_q(SimQ(*row), automatic=True)
        sim.step()
        positions, solved = evaluation.measure_arm(mover, obj)
        actual = joint_row(mover.four_dof_q(positions))
        report = evaluation.sample(sim.go2_entity, obj, actual, row, dt,
                                   dict(zip(mover.joint_names, positions, strict=True)), solved)
        if report["physical_fault"] or np.any(abs(row - actual) > [.008, .12, .12, .12]):
            break
    print(json.dumps(dict(variant=variant, tick=tick, target=target, error=(row-actual).tolist(),
                          evaluation=report), indent=2, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variant", choices=("original", "mirror", "flip", "entry", "upper"))
    run(parser.parse_args().variant)
