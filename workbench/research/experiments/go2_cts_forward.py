"""Single-seed flat forward speed and braking sweep in the pinned Sim image."""
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch

import go2_flat_ab as ab


def main():
    resources = ab.build_scene()
    scene, robot, legs = resources[:3]
    filename, digest = ab.FILES['cts']
    path = Path(__file__).with_name(filename)
    assert sha256(path.read_bytes()).hexdigest() == digest
    policy = torch.jit.load(str(path), map_location='cpu').eval()
    speeds = [.5, .75, 1., 1.25]
    for pose, arm in ab.POSES.items():
        traces = []
        for speed in speeds:
            ab.reset_case(*resources, arm)
            traces.append(ab.replay(scene, robot, legs, policy, 'cts', 4, forward_speed=speed))
            print(pose, speed, flush=True)
        np.savez_compressed(f'{pose}.npz', trace=np.stack(traces, axis=1), speeds=speeds, dt=.02)


if __name__ == '__main__':
    main()
