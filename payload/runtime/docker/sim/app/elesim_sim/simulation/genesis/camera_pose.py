"""Replay the same live authored-pose gathers at each measured camera deadline."""
from __future__ import annotations

import numpy as np


class CameraPoseReader:
    """Fixed single-environment scene only. Cache operations, never poses."""

    @staticmethod
    def binding(robot, target):
        solver = getattr(robot, "_solver", None)
        packet = getattr(solver, "_prescribed_view", None)
        if (not getattr(packet, "is_cuda", False) or solver.n_envs != 0
                or solver._requires_grad or solver._subscribers
                or (target is not None and getattr(target, "_solver", None) is not solver)):
            return None
        return (robot, target, packet, solver.dyn_state, solver._links_offset_pos, solver._links_offset_quat)

    def __init__(self, binding):
        import torch

        self.binding_key = binding
        robot, target, packet = binding[:3]

        def fields():
            values = [robot.get_pos(), robot.get_quat(), robot.get_dofs_position()]
            if target is not None:
                values.extend((target.get_pos(), target.get_quat()))
            return [value.detach().reshape(-1) for value in values]

        current = torch.cuda.current_stream(packet.device)
        stream = torch.cuda.Stream(device=packet.device)
        stream.wait_stream(current)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.stream(stream):
            warm = fields()
            self.cuts = np.cumsum([v.numel() for v in warm[:-1]])
            self.device = torch.cat(warm)
            self.host = torch.empty_like(self.device, device="cpu", pin_memory=True)
            self.graph.capture_begin(capture_error_mode="thread_local")
            try:
                torch.cat(fields(), out=self.device)
            finally:
                self.graph.capture_end()
        current.wait_stream(stream)

    def read(self):
        self.graph.replay()
        self.host.copy_(self.device)
        # The render consumer can retain a pose after the next graph replay.
        return np.split(self.host.numpy().astype(float, copy=True), self.cuts)

    def enqueue(self):
        """Record the exact current pose; don't wait for physics on the caller.

        The device packet can be overwritten only by a later replay (same
        stream). The pinned allocator tracks the DMA even when a superseded
        camera deadline drops the last Python reference to the host buffer.
        """
        import torch

        host = torch.empty_like(self.host, pin_memory=True)
        ready = torch.cuda.Event(blocking=True)
        self.graph.replay()
        host.copy_(self.device, non_blocking=True)
        ready.record(torch.cuda.current_stream(self.device.device))
        cuts = self.cuts

        def resolve():
            ready.synchronize()
            return np.split(host.numpy().astype(float, copy=True), cuts)

        return resolve
