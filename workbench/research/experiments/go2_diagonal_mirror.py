"""Track diagonal velocity in the departure frame with a left-canonical CTS actor."""
import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
import torch

import go2_flat_ab as ab
from go2_cts_rollout import Plant
from go2_cts_actor import CTSActor, CTSHistory
from go2_planted_mirror import LeftPlanted


class DiagonalPolicy:
    """CTS observations are leg-major, and the action history is in physical leg order."""

    def __init__(self, actor_path):
        self.actor = CTSActor.from_export(actor_path).eval()
        self.mirror = LeftPlanted(self.actor)

    @torch.no_grad()
    def action(self, frames, right):
        canonical = torch.where(right[:, None, None], self.mirror.history(frames), frames)
        task = frames.new_zeros(len(frames), 6)
        action = self.actor(canonical, task)
        return torch.where(right[:, None], self.mirror.joints(action), action)


def tracking_command(goal, elapsed, xy, yaw_error, yaw_rate, yaw_integral):
    """Return body-frame CTS commands for a line fixed to the departure heading."""
    reference = goal * elapsed[:, None]
    correction = np.clip(1.5*(reference-xy), -.18, .18)
    desired = goal*1.09 + correction
    c, s = np.cos(yaw_error), np.sin(yaw_error)
    return np.column_stack((c*desired[:, 0] + s*desired[:, 1],
                            -s*desired[:, 0] + c*desired[:, 1],
                            np.clip(-5*yaw_error - .10*yaw_rate - 6*yaw_integral, -.55, .55)))


def render(path, encoder, robot, frames):
    import subprocess
    import go2_loop_mesh_video as mesh

    mesh.W, mesh.H = 480, 290
    gl = mesh.gl_context()
    objects = mesh.geometry(gl, ab.MODEL/'robot.urdf', [link.name for link in robot.links])
    names = ('Forward left', 'Forward right', 'Backward left', 'Backward right')
    with subprocess.Popen([encoder, '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'bgr24',
                           '-s', '960x580', '-r', '25', '-i', '-', '-c:v', 'libx264',
                           '-threads', '3', '-pix_fmt', 'yuv420p', '-movflags', '+faststart',
                           str(path)], stdin=subprocess.PIPE) as proc:
        for age, xyz, quat, base in frames:
            rot = Rotation.from_quat(quat[..., [1,2,3,0]].reshape(-1,4)).as_matrix()
            rot = rot.reshape(*quat.shape[:2],3,3)
            panels = []
            for i, name in enumerate(names):
                panel = np.ascontiguousarray(mesh.render(gl, objects, xyz[i], rot[i], base[i]))
                mesh.label(panel, f'{name}   {age*.02:.2f} s', (12, 25))
                panels.append(panel)
            proc.stdin.write(np.vstack([np.hstack(panels[:2]), np.hstack(panels[2:])]).tobytes())
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError('Video encoding failed')


def replay(actor_path, out, starts, encoder=None, brake_study=None, video_start=0, left_only=False, *, plant=None, policy=None, walk_ticks=None, forward_only=False, reflect_left_warmup=False):
    if reflect_left_warmup and not left_only:
        raise ValueError("Reflected warmup is a left-only training augmentation")
    directions = np.array([(x, y) for x in (.8, -.8) for y in (.35, -.35)])
    if left_only:
        directions=directions[directions[:,1]>0]
    if forward_only:
        directions = directions[directions[:,0]>0]
    # Both directions in a mirror pair start from the same physical state.
    goal = np.tile(directions, (len(starts), 1))
    wait = np.repeat([wait for wait, _ in starts], len(directions))
    heading = np.repeat([yaw for _, yaw in starts], len(directions))
    n = len(goal)
    if plant is None:
        plant = Plant(n//2)
    plant.initial_qpos[:] = plant.initial_qpos[0].copy()
    plant.set_heading(heading)
    plant.targets[:] = plant.targets[0].copy()
    plant.reset()
    if policy is None:
        policy = DiagonalPolicy(actor_path)
    video = []
    video_lane = 4*video_start
    video_slice = slice(video_lane, video_lane+4)
    mirror_error = 0.
    history = CTSHistory(n)
    sign = np.sign(goal[:, 1])
    axis = np.zeros((n, 2))
    origin = np.zeros((n, 2))
    yaw0 = np.zeros(n)
    yaw_integral = np.zeros(n)
    records = []
    duration = np.full(n,300) if walk_ticks is None else np.repeat(walk_ticks,len(directions))
    post_ticks = 110 if brake_study is not None else 100
    if brake_study is not None:
        brake_study.attach(plant, goal, wait, heading)
    for tick in range(int((wait+duration).max()) + post_ticks + 1):
        pos, quat, inv, vel, omega = plant.state()
        yaw = Rotation.from_quat(quat[:, [1, 2, 3, 0]]).as_euler('xyz')[:, 2]
        age = tick - wait
        start = age == 0
        yaw0[start] = yaw[start]
        axis[start] = np.column_stack((np.cos(yaw[start]), np.sin(yaw[start])))
        origin[start] = pos[start, :2]
        side = axis[:, ::-1] * [-1, 1]
        delta = pos[:, :2] - origin
        xy = np.column_stack(((axis*delta).sum(1), (side*delta).sum(1)))
        yaw_error = np.arctan2(np.sin(yaw-yaw0), np.cos(yaw-yaw0))
        command = np.zeros((n, 3))
        active = (age >= 0) & (age < duration)
        # Lead compensates the measured CTS speed shortfall. Position feedback
        # removes persistent drift and leaves the robot free to oscillate per step.
        time = np.maximum(age*.02, 0.)
        yaw_integral[active] = np.clip(yaw_integral[active] + .02*yaw_error[active], -.05, .05)
        command[active] = tracking_command(goal[active], time[active], xy[active],
                                            yaw_error[active], omega[active, 2], yaw_integral[active])
        if brake_study is not None and hasattr(brake_study,'cts_brake_command'):
            brake_study.cts_brake_command(command,age-duration,vel,omega,yaw_error,plant)
        q, dq = plant.joints()
        sensors = np.column_stack((omega*.25, inv.apply([0, 0, -1]), command*[2, 2, .25],
                                   (q-ab.REF)[:, ab.LEG_ORDER], dq[:, ab.LEG_ORDER]*.05))
        frames = history.append(torch.from_numpy(sensors.astype('f')))
        right = torch.from_numpy(((sign < 0) & (age >= 0)) | (reflect_left_warmup & (age < 0)))
        physical = policy.action(frames, right)
        # Replay reflected observations through the opposite branch. Compare all
        # 12 final actions; the CTS reference pose also obeys the same reflection.
        reflected = policy.action(policy.mirror.history(frames), ~right)
        error = (physical - policy.mirror.joints(reflected)).abs().max().item()
        mirror_error = max(mirror_error, error)
        if encoder and 0 <= age[video_lane] <= duration[video_lane]+post_ticks and age[video_lane]%2 == 0:
            video.append((age[video_lane], plant.robot.get_links_pos()[video_slice].cpu().numpy().copy(),
                          plant.robot.get_links_quat()[video_slice].cpu().numpy().copy(), pos[video_slice].copy()))
        history.applied(physical)
        records.append(np.column_stack((age, xy, np.degrees(yaw_error), vel[:, :2], pos[:, 2], command)))
        if brake_study is not None and np.any(age >= duration):
            brake_study.step(plant, age-duration, physical, yaw0)
        else:
            plant.tick(physical, False)
    if mirror_error != 0.:
        raise AssertionError(f'Mirror action mismatch: {mirror_error}')
    data = np.asarray(records)
    rows = []
    for i, (vx, vy) in enumerate(goal):
        lane = data[:, i]
        motion = lane[(lane[:, 0]>=0) & (lane[:, 0]<=duration[i])]
        steady = motion[50:-1]
        cross = (vx*motion[:, 2]-vy*motion[:, 1])/np.hypot(vx, vy)
        rows.append(dict(wait=int(wait[i]), heading=heading[i], vx=vx, vy=vy,
                         actual_vx=steady[:, 4].mean(), actual_vy=steady[:, 5].mean(),
                         dx=motion[-1, 1], dy=motion[-1, 2], max_cross_m=abs(cross).max(),
                         max_yaw_deg=abs(motion[:, 3]).max(), final_second_yaw_deg=motion[-50:, 3].mean(),
                         min_z=motion[:, 6].min(), mirror_action_error=mirror_error))
    out.mkdir(parents=True, exist_ok=True)
    with (out/'summary.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    np.savez_compressed(out/'trace.npz', data=data, goal=goal, wait=wait, heading=heading)
    if brake_study is not None:
        brake_study.save(out)
    if encoder:
        render(out/'realtime.mp4', encoder, plant.robot, video)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('actor', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--encoder')
    args = parser.parse_args()
    starts = [(wait, yaw) for yaw in (0., .05) for wait in (100, 87)]
    starts += [(wait, yaw) for yaw in (-.06, .025) for wait in (94, 103)]
    replay(args.actor, args.out, starts, args.encoder)
