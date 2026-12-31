"""Signed public interventions on the AE-385 baseline. Never use as qualification."""
import json

from workbench.research.experiments.go2_repair_evaluation import controller


def motor_plan():
    cases = []
    # Joint-major thigh indices, FL FR RL RR. The first pulse is beyond the
    # recorded window to exercise exactly the same logic with residual zero.
    for phase, start, joint in (
        ("off", 608, 4), ("launch", 2, 4), ("handoff", 152, 6),
        ("prebrake", 380, 5), ("decel", 390, 5),
        ("placement", 460, 6), ("settle", 474, 6),
    ):
        for sign in ((1,) if phase == "off" else (-1, 1)):
            name = f"motor-{phase}-{('plus' if sign > 0 else 'minus')}"
            case = controller(dict(key="AE", n=385, tail=220, name=name), "D2")
            case["robust"] = dict(mode="pulse", begin=start, end=start+4,
                                  joint=joint, amplitude=sign*.006)
            cases.append(case)
    return cases


if __name__ == "__main__":
    print(json.dumps(motor_plan(), allow_nan=False, indent=2))
