"""Observe replay return counts without replacing the simulator's substep method."""
from hashlib import sha256
from pathlib import Path
import sys
import numpy as np


class ReplayAudit:
    def __init__(self, scene):
        from genesis.engine import simulator
        self.sim = scene.sim
        self.owner = simulator
        self.fn = simulator.replay_middle
        self.history = []
        self.current = None
        modules = {Path(m.__file__).resolve() for m in list(sys.modules.values())
                   if getattr(m, "__file__", None) and
                   Path(m.__file__).name.startswith("quadrants_python.") and str(m.__file__).endswith(".so")}
        if len(modules) != 1:
            raise RuntimeError(f"expected one loaded extension, got {modules}")
        self.native = sha256(modules.pop().read_bytes()).hexdigest()

        def observe(sim, runtime, records, prescribed):
            count = self.fn(sim, runtime, records, prescribed)
            if sim is self.sim and self.current is not None:
                self.current[3] += 1
                self.current[4] = int(prescribed)
                self.current[5] += count
                self.current[6] = int(hasattr(type(runtime.prog), "_launch_rigid_repeats"))
            return count
        simulator.replay_middle = observe

    def before(self, k, moving):
        self.start = self.sim._cur_substep_global
        self.current = [k, int(moving), int("substep" in vars(self.sim.rigid_solver)), 0, -1, 0, 0]

    def after(self):
        self.history.append(self.current + [self.sim._cur_substep_global - self.start])
        self.current = None

    def finish(self):
        self.owner.replay_middle = self.fn
        return dict(g2_replay=np.asarray(self.history), g2_native=self.native)
