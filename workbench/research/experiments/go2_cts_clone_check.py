"""Collect original CTS inputs during Genesis replay, then check batched subset resets."""
import json
from pathlib import Path

import numpy as np
import torch

import go2_flat_ab as ab
from go2_cts_actor import CTSActor, CTSHistory


class Recorder:
    def __init__(self, policy):
        self.policy = policy
        self.rows = []

    def reset(self):
        self.policy.reset()
        self.rows = []

    def __call__(self, observation):
        self.rows.append(observation.clone())
        return self.policy(observation)


def main():
    path = Path(__file__).with_name(ab.FILES['cts'][0])
    resources = ab.build_scene()
    model = CTSActor.from_export(path)
    originals = [torch.jit.load(str(path)).eval() for _ in range(2)]
    tapes = []
    for i, (pose, arm) in enumerate(ab.POSES.items()):
        ab.reset_case(*resources, arm)
        recorder = Recorder(originals[i])
        ab.replay(*resources[:3], recorder, 'cts', 12 if i == 0 else 4)
        tapes.append(torch.cat(recorder.rows))
    sensors = torch.stack(tapes, dim=1)
    history = CTSHistory(2)
    for original in originals:
        original.reset()
    maxima = {}
    first_examples = []
    counts = {}
    for tick, obs in enumerate(sensors):
        if tick in (131, 337):
            lane = int(tick == 337)
            history.reset([lane])
            originals[lane].reset()
        task = torch.zeros(2, 6)
        task[:, tick % 4] = 1
        task[:, 4:] = torch.tensor([.012, -.009])
        frames = history.append(obs[:, :33])
        expected = torch.cat([m(frames[i:i+1, -1]) for i, m in enumerate(originals)])
        actual = model(frames, task)
        history.applied(expected)
        key = 'partial_reset' if tick in (131, 337) else 'first' if tick == 0 else 'full' if tick >= 4 else 'filling'
        action_error = (expected-actual).abs().max().item()
        ref = torch.as_tensor(ab.REF, dtype=torch.float32)
        # Independent CTS leg-major -> canonical joint-major conversion.
        goal = ref + .25 * actual.reshape(2, 4, 3).transpose(1, 2).reshape(2, 12)
        expected_goal = ref + .25 * expected[:, ab.JOINT_ORDER]
        error = np.array([action_error, (goal-expected_goal).abs().max().item()])
        maxima[key] = np.maximum(maxima.get(key, [0., 0.]), error).tolist()
        counts[key] = counts.get(key, 0) + 1
        if tick in (0, 4, 131, 337):
            first_examples.append((frames.clone(), task.clone(), expected.clone()))
    np.savez_compressed('examples.npz', **dict(zip(('history','task','original'), (
        torch.stack(items).numpy() for items in zip(*first_examples)))))
    with torch.enable_grad():
        model(frames.detach(), task).square().mean().backward()
        assert all(p.grad is not None and p.grad.isfinite().all() and p.grad.abs().max()>0
                   for p in model.parameters())
    report = dict(counts=counts, max_abs_action_goal=maxima, tolerance=1e-5, updates=0)
    Path('parity.json').write_text(json.dumps(report, indent=2))
    assert np.max(list(maxima.values())) <= report['tolerance'], report
    torch.save({'actor': model.state_dict(), 'updates': 0}, 'actor-init.pt')
    print(report, flush=True)


if __name__ == '__main__':
    main()
