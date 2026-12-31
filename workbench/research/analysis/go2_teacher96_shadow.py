"""Replay the registered public observations through the untrained student.

No gradients, fit, teacher labels, runtime hooks or checkpoints. The public
collection predates the split sensor timestamps. Admit only verifiable
zero-delay tapes and never derive an arm command from a future trajectory.
"""
from __future__ import annotations

import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch

from ..experiments import go2_teacher96_student as student
from ..experiments.go2_teacher96_action import confirmed_support


def observations(data):
    case = json.loads(str(data["case"]))
    sensor = data["rl_sensors"]
    feedback = data["robust_feedback"]
    phases = data["robust_phase"]
    n = len(feedback)
    if (case.get("domain") != "gen2-arm" or case.get("delay", 0)
            or n == 0 or sensor.shape != (n, 26) or feedback.shape != (n, 52)
            or phases.shape != (n,) or not np.all(sensor[:, :2] == np.arange(n)[:, None])):
        raise ValueError("not a registered synchronous trace")
    # Ground truth can reject a claim of zero delay, never feed the actor.
    rows = data["rows"][:-1]
    check = np.c_[rows[:, 56:59], np.deg2rad(rows[:, 4:7]), rows[:, 14:20],
                  rows[:, 10:14], rows[:, 20:56]]
    if check.shape != feedback.shape or not np.allclose(check, feedback, rtol=0, atol=2.e-14):
        raise ValueError("delivered feedback clock or row mapping mismatch")
    encoder = student.Encoder()
    x = np.empty((n, student.INPUTS), np.float32)
    mask = np.zeros((n, 9), bool)
    for k, (fb, arm, phase) in enumerate(zip(feedback, sensor, phases, strict=True)):
        supports = confirmed_support(fb, feedback[k-1] if k else None, phase)
        frame = encoder.step(
            k, feedback=fb, arm_q=student.arm_axes(arm[2:14]),
            arm_dq=student.arm_axes(arm[14:]), sensor_stamps=np.full(4, arm[1]),
            valid=np.ones(4, bool), support=supports, phase=phase,
            previous_residual=np.zeros(9), limited=np.zeros(9, bool),
            eligible=np.arange(9) < 6,
        )
        x[k], mask[k] = frame.features, frame.decision
    return torch.from_numpy(x[None]), torch.from_numpy(mask[None])


@torch.inference_mode()
def replay(policy, x, mask):
    """Check recurrent continuity across uneven chunk boundaries, including odd ticks."""
    full = policy(x, mask, first_tick=0)
    if (full.action.count_nonzero() or not torch.equal(full.decision, mask)
            or not torch.isfinite(full.wrench).all() or not torch.isfinite(full.value).all()):
        raise ValueError("student initialization or valid channel mismatch")
    memory = None
    err = 0.
    for k in range(0, x.size(1), 63):
        span = slice(k, k+63)
        chunk = policy(x[:, span], mask[:, span], first_tick=k, hidden=memory)
        memory = chunk.hidden
        for left, right in ((chunk.wrench, full.wrench[:, span]),
                            (chunk.value, full.value[:, span]),
                            (chunk.action, full.action[:, span])):
            torch.testing.assert_close(left, right, rtol=0., atol=3.e-6)
            err = max(err, float((left-right).abs().max()))
    torch.testing.assert_close(memory, full.hidden, rtol=0., atol=3.e-6)
    return dict(ticks=x.size(1), even=(x.size(1)+1)//2,
                mask_ticks=int(mask.any(dim=2).sum()), nonzero=0, max_abs=err)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    a = parser.parse_args()
    public = student.public_sources()
    torch.set_num_threads(1)
    torch.manual_seed(226102)
    # Enable all six implemented coordinates to test that zero initialization
    # works even without the default global veto. Never apply an output.
    policy = student.Student(approved=np.arange(9) < 6).eval()
    reports = {}
    with student.INVENTORY.open() as source:
        for r in csv.DictReader(source):
            pin = r["sha256"]
            if pin in reports:
                continue
            p = a.base / r["relative_to_bound320"]
            if pin not in public or p.is_symlink() or sha256(p.read_bytes()).hexdigest() != pin:
                raise ValueError("unknown or damaged tape")
            with np.load(p, allow_pickle=False) as data:
                reports[pin] = replay(policy, *observations(data))
    if set(reports) != public or len(reports) != 40:
        raise ValueError("public set mismatch")
    summary = {k:sum(d[k] for d in reports.values()) for k in ("ticks","even","mask_ticks","nonzero")}
    summary.update(episodes=len(reports), max_abs=max(d["max_abs"] for d in reports.values()),
                   parameters=sum(p.numel() for p in policy.parameters()), features=student.INPUTS,
                   train=False, actuate=False, torch=str(torch.__version__))
    a.out.mkdir(parents=True, exist_ok=False)
    (a.out/"report.json").write_text(json.dumps(dict(summary=summary, episodes=reports),
                                               indent=2, allow_nan=False)+"\n")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
