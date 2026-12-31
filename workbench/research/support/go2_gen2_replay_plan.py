"""Isolate stale position servo and post-step ideal position restoration at Home."""
import json
from pathlib import Path
import sys

from workbench.research.support.go2_gen2_baseline import baseline


def replay_plan(arm):
    base = next(c for c in baseline() if c["name"]=="d2-AE-385")
    plan = []
    for release in (False, True):
        for restore in (False, True):
            case = dict(base, name=f"servo-{int(release)}-{int(restore)}", gen2_replay=True,
                        arm_diagnostics=True, release_arm_servo=release, dynamic=restore)
            plan.append(case)
    for c in arm:
        if c["name"].endswith(("-quiet", "-offset", "-offset-trace")):
            plan.append(dict(c, gen2_replay=True))
    if len(plan)!=16:
        raise ValueError("missing replay probes")
    return plan


if __name__ == "__main__":
    print(json.dumps(replay_plan(json.loads(Path(sys.argv[1]).read_text())), allow_nan=False))
