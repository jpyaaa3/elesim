"""One current, compact Genesis 1.4.5 contact solve for both sides of a grasp."""
from __future__ import annotations

import numpy as np


def _entity_contacts(rows, entity):
    # RigidEntity.get_contacts(exclude_self_contact=False) uses global geom
    # ranges, not link names. Include self contacts and keep solver order.
    first, last = entity.geom_start, entity.geom_end
    a, b = rows["geom_a"], rows["geom_b"]
    keep = ((a >= first) & (a < last)) | ((b >= first) & (b < last))
    return dict(valid_mask=np.ones(np.count_nonzero(keep), dtype=bool),
                link_a=rows["link_a"][keep], link_b=rows["link_b"][keep],
                normal=rows["normal"][keep], position=rows["position"][keep],
                penetration=rows["penetration"][keep], force_a=-rows["force"][keep])


def read_contacts(robot, target):
    """Return independent host arrays, or None for other entity backends."""
    solver = getattr(robot, "_solver", None)
    if (solver is None or solver is not getattr(target, "_solver", None)
            or getattr(solver, "n_envs", None) != 0 or not hasattr(solver, "collider")):
        return None
    # Trimming synchronizes the contact count once, but avoids gathering
    # max_candidate_contacts for every field and two CUDA nonzero fences.
    raw = solver.collider.get_contacts(as_tensor=True, to_torch=True, is_padded=False)
    if getattr(raw["force"], "is_cuda", False):
        import torch

        # Keep integer IDs bit-exact. Each field gets a view in one packet.
        parts = []
        layout = []
        for key, value in raw.items():
            flat = value.detach().contiguous().reshape(-1).view(torch.uint8)
            parts.append(flat)
            layout.append((key, value.shape, value.dtype, flat.numel()))
        host = torch.cat(parts).cpu()
        offset = 0
        rows = {}
        for key, shape, dtype, size in layout:
            rows[key] = host[offset:offset + size].view(dtype).reshape(shape).numpy()
            offset += size
    else:
        rows = {k: np.asarray(v) for k, v in raw.items()}
    return _entity_contacts(rows, robot), _entity_contacts(rows, target)


class SolvedFrameReader:
    """Capture the public pose and ordered contact gathers for one fixed scene.

    A capacity overflow repeats the query on the same solved state. There is no
    truncation, detector change or cross-step caching of observations.
    """

    _CAPACITY = 128

    @classmethod
    def create(cls, robot, target):
        solver = getattr(robot, "_solver", None)
        if (solver is None or solver is not getattr(target, "_solver", None)
                or getattr(solver, "_prescribed_packet", None) is None
                or solver.n_envs != 0 or solver._requires_grad or solver._subscribers
                or getattr(solver.collider, "_contact_data", None) is None):
            return None
        import torch

        device = solver.collider._contact_data["force"].device
        if device.type != "cuda":
            return None
        return cls(robot, target, solver, device)

    def __init__(self, robot, target, solver, device):
        import torch

        self.robot, self.target = robot, target
        self._binding = self._sources(solver)
        self._graph = torch.cuda.CUDAGraph()
        current = torch.cuda.current_stream(device)
        stream = torch.cuda.Stream(device=device)
        stream.wait_stream(current)
        with torch.cuda.stream(stream):
            # Warm allocators before recording. Pose reads use authored frames.
            packet = self._pack(solver)
            self._host = torch.empty_like(packet, device="cpu", pin_memory=True)
            self._graph.capture_begin(capture_error_mode="thread_local")
            try:
                self._device = self._pack(solver)
            finally:
                self._graph.capture_end()
        current.wait_stream(stream)
        # These views never escape read(). Only the contents of the pinned
        # packet change between replays, not the shape, offsets or dtypes.
        self._views = {k: self._host[span].view(dtype).reshape(shape).numpy()
                       for k, shape, dtype, span in self._layout}

    @staticmethod
    def _sources(solver):
        return (solver.dyn_state, solver._links_offset_pos, solver._links_offset_quat,
                solver.collider.collider_state, solver.collider._contact_data)

    def _pack(self, solver):
        import torch

        from genesis.utils.misc import qd_to_torch

        # Same logical permutation as Collider.get_contacts. Capturing the
        # public cached tensors would freeze the first solve's gather.
        collider = solver.collider
        state = collider.collider_state
        count = qd_to_torch(state.n_contacts, copy=False)
        config = collider.collider_config
        if config.has_prunable_contacts or config.has_non_box_plane_convex_convex:
            order = qd_to_torch(state.contact_sort_idx, transpose=True, copy=False)[0]
            idx = order[:self._CAPACITY].clamp(0, order.numel() - 1)
            raw = {k: v[0].index_select(0, idx) for k, v in collider._contact_data.items()}
        else:
            raw = {k: v[0, :self._CAPACITY] for k, v in collider._contact_data.items()}
        # Read all local DOFs with a static slice. The mover selects its
        # authored order on the host, including non-contiguous arm layouts.
        fields = dict(joints=self.robot.get_dofs_position(),
                      pos=self.robot.get_links_pos(), quat=self.robot.get_links_quat(),
                      target_pos=self.target.get_pos(), target_quat=self.target.get_quat(),
                      count=count.reshape(1))
        fields.update(raw)
        # Byte views preserve both integer indices and floating point values.
        pieces = []
        offset = 0
        self._layout = []
        for key, value in fields.items():
            flat = value.contiguous().reshape(-1).view(torch.uint8)
            pieces.append(flat)
            self._layout.append((key, value.shape, value.dtype, slice(offset, offset + flat.numel())))
            offset += flat.numel()
        return torch.cat(pieces)

    def read(self):
        snapshot = self.read_with_joints()
        return None if snapshot is None else snapshot[1]

    def read_with_joints(self):
        """Independent DOFs, poses and contacts from one pre-restore solve."""
        solver = self.robot._solver
        if solver._subscribers or any(a is not b for a, b in zip(self._binding, self._sources(solver))):
            return None
        self._graph.replay()
        self._host.copy_(self._device)
        fields = self._views.copy()
        n = int(fields.pop("count")[0])
        if n < 0 or n > len(fields["force"]):
            return None
        poses = tuple(fields.pop(k).copy() for k in ("pos", "quat", "target_pos", "target_quat"))
        joints = fields.pop("joints").copy()
        rows = {k: v[:n] for k, v in fields.items()}
        pair = _entity_contacts(rows, self.robot), _entity_contacts(rows, self.target)
        return joints, (poses, pair)
