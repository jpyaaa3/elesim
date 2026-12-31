"""Physical perturbation trace, isolated from controller inputs."""
import numpy as np

if __package__:
    from .go2_gen2_impact import parse_plan
    from .go2_gen2_physics import WrenchTrace, trajectory
else:
    from go2_gen2_impact import parse_plan
    from go2_gen2_physics import WrenchTrace, trajectory


class ImpactTrace(WrenchTrace):
    def __init__(self, profile, case, ticks, scene, robot, ab):
        # A budget cut must preserve the registered waveform and recovery deadline.
        horizon = ticks
        if "training_limit" in case:
            horizon = case["n"] + case["tail"]
            if (case.get("split") != "train" or "train_block" not in case
                    or type(ticks) is not int or type(case["training_limit"]) is not int
                    or case["training_limit"] != ticks or not 0 < ticks <= horizon):
                raise ValueError("unregistered impact budget")
        events, plan = parse_plan(profile, horizon)
        if case.get("push") or any(row["type"] == "push" for row in case.get("events", ())):
            raise ValueError("multiple force sources")
        if "gen2_probe" in case:
            arm = case["gen2_probe"]
            if arm["pulse_tick"] is not None or arm["trace_substeps"] is not False:
                raise ValueError("conflicting arm calibration")
            self.q = trajectory(case)
        super().__init__(scene, robot, ab, profile["trace_substeps"])
        self.poses = []
        self.starts = {e.start for e in events}
        self.onsets = []
        self.steps = {}
        for event, (forces, _) in zip(events, plan):
            link = robot.get_link(event.link)
            if link.name != event.link:
                raise ValueError("unresolved surface link")
            for i, force in enumerate(forces):
                self.steps[event.start+i] = (link, event.point_local_m, force)

    def before(self, k, moving):
        self.kernels.append([k, int(moving), int(hasattr(self.rigid, "stage_prescribed"))])
        if k not in self.steps:
            return
        link, point, force = self.steps[k]
        # Record a separate pose sample. Film poses are only saved every fourth tick.
        ids = [link.idx_local]
        ref = self.ab.gs.link_ref_frame.link_origin
        if k in self.starts:
            all_ids = [item.idx_local for item in self.robot.links]
            pos = self.robot.get_links_pos(links_idx_local=all_ids, ref=ref, relative=True)
            rot = self.robot.get_links_quat(links_idx_local=all_ids, relative=True)
            self.onsets.append(np.column_stack((self.ab.array(pos).reshape(len(all_ids), 3),
                                                self.ab.array(rot).reshape(len(all_ids), 4))))
        xyz = self.robot.get_links_pos(links_idx_local=ids, ref=ref, relative=True)
        quat = self.robot.get_links_quat(links_idx_local=ids, relative=True)
        self.poses.append(np.r_[self.ab.array(xyz), self.ab.array(quat)])
        self.inject(k, link, point, force)

    def export(self):
        return dict(super().export(), g2_onset_poses=np.asarray(self.onsets),
                    g2_impact_pose=np.asarray(self.poses).reshape(-1, 7))
