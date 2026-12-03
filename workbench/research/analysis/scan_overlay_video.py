"""Draw recorded raw captures and the exported world-frame mesh on an observer recording."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import tarfile

import cv2
import numpy as np


def project(points, world_from_camera, intrinsics):
    rotation = world_from_camera[:3, :3]
    camera = (points - world_from_camera[:3, 3]) @ rotation
    fx, fy, cx, cy = intrinsics[:4]
    valid = np.isfinite(camera).all(axis=1) & (camera[:, 2] > .02)
    pixels = np.zeros((len(camera), 2), dtype=np.int32)
    pixels[valid] = np.rint(camera[valid, :2] / camera[valid, 2, None] * [fx, fy] + [cx, cy])
    return pixels, camera[:, 2], valid


def observer_calibration(eye, lookat, fov, width, height):
    forward = np.asarray(lookat, dtype=float) - eye
    if np.hypot(*forward[:2]) < 1e-9 or not 0 < fov < 180:
        raise ValueError('expected a nonvertical observer and a valid vertical FOV')
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, [0., 0., 1.])
    right /= np.linalg.norm(right)
    down = np.cross(forward, right)
    transform = np.eye(4)
    transform[:3, :3] = np.column_stack((right, down, forward))
    transform[:3, 3] = eye
    focal = height / (2 * np.tan(np.deg2rad(fov) / 2))
    return transform, (focal, focal, (width-1)/2, (height-1)/2)


def read_reconstruction(archive, job):
    with tarfile.open(archive) as tar:
        def read(path):
            return tar.extractfile(f'{job}/{path}')
        report = json.load(read('scan.json'))
        captures = []
        for row in report['views']:
            if not row['accepted']:
                continue
            index = row['view']
            with np.load(read(f'silhouettes/{index:03d}.npz'), allow_pickle=False) as raw:
                pose = raw['estimated_world_from_camera']
                local = raw['observed_camera']
                if int(raw['seq']) != row['seq']:
                    raise ValueError('RGB-D sequence does not match scan report')
            world = local @ pose[:3, :3].T + pose[:3, 3]
            captures.append(world)
        scene = json.load(read('scene/scene.json'))
        if scene['frame_id'] != 'world' or scene['units'] != 'm':
            raise ValueError('expected a metric world-frame reconstruction')
        target = next(obj for obj in scene['objects'] if obj['role'] == 'target')
        vertices, faces = [], []
        for line in read(f"scene/{target['mesh_file']}"):
            fields = line.split()
            if fields and fields[0] == b'v':
                vertices.append([float(x) for x in fields[1:4]])
            elif fields and fields[0] == b'f':
                if len(fields) != 4:
                    raise ValueError('expected triangulated reconstruction')
                faces.append([int(x.split(b'/')[0])-1 for x in fields[1:]])
    if not captures or not faces:
        raise ValueError('missing captured views or mesh geometry')
    return captures, (np.asarray(vertices), np.asarray(faces))


def point_layer(captures, pose, intrinsics, shape):
    ink = np.zeros(shape, np.uint8)
    height, width = shape[:2]
    for index, world in enumerate(captures):
        pixels, _, valid = project(world, pose, intrinsics)
        u, v = pixels.T
        visible = valid & (u >= 0) & (u < width) & (v >= 0) & (v < height)
        color = [(239, 237, 52), (110, 255, 103), (249, 155, 98)][index % 3]
        for x, y in np.unique(pixels[visible], axis=0):
            cv2.circle(ink, (int(x), int(y)), 1, color, -1)
    return ink


def mesh_layer(mesh, pose, intrinsics, shape):
    vertices, faces = mesh
    pixels, depth, valid = project(vertices, pose, intrinsics)
    visible = faces[valid[faces].all(axis=1)]
    paint_order = (-depth[visible].mean(axis=1)).argsort()
    lines = pixels[visible]
    xyz = vertices[visible]
    normal = np.cross(xyz[:, 1]-xyz[:, 0], xyz[:, 2]-xyz[:, 0])
    norm = np.maximum(np.linalg.norm(normal, axis=1), 1e-12)
    shade = .55 + .45 * abs((normal @ np.array([.24, -.83, .50])) / norm)
    ink = np.zeros(shape, np.uint8)
    for i in paint_order:
        color = tuple((shade[i] * np.array([255, 176, 82])).tolist())
        cv2.fillConvexPoly(ink, lines[i], color)
    return ink


def blend(base, ink, opacity):
    mixed = cv2.addWeighted(base, 1.-opacity, ink, opacity, 0.)
    return np.where(np.any(ink, axis=2, keepdims=True), mixed, base)


def fit_crop(image, shape, bounds):
    x0, y0, x1, y1 = bounds
    crop = image[y0:y1, x0:x1]
    return cv2.resize(crop, (shape[1], shape[0]), interpolation=cv2.INTER_LINEAR)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('archive', type=Path)
    parser.add_argument('--observer-eye', type=float, nargs=3, required=True)
    parser.add_argument('--observer-lookat', type=float, nargs=3, required=True)
    parser.add_argument('--observer-fov', type=float, required=True)
    args = parser.parse_args()

    report = json.loads((args.run/'report.json').read_text())
    job = report['scan']['job_id']
    captures, mesh = read_reconstruction(args.archive, job)
    marks = [m for m in report['scan_video_marks'] if m['job_id'] == job]
    view_at = [next(m['video_s'] for m in marks if m['views'] >= i)
               for i in range(1, len(captures)+1)]
    mesh_at = next(m['video_s'] for m in marks if m['completed'])
    original = args.run/'observer.mp4'
    cap = cv2.VideoCapture(str(original))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    shape = (height, width, 3)
    pose, intrinsics = observer_calibration(args.observer_eye, args.observer_lookat,
                                           args.observer_fov, width, height)
    raw = [point_layer(captures[:i], pose, intrinsics, shape)
           for i in range(1, len(captures)+1)]
    final = mesh_layer(mesh, pose, intrinsics, shape)
    visible_bounds = np.column_stack(np.where(np.any(final, axis=2)))[:, ::-1]
    if not len(visible_bounds):
        raise ValueError('reconstruction projects outside the observer recording')
    center = (visible_bounds.max(axis=0) + visible_bounds.min(axis=0))//2
    radius = min(height//2, width//2, 270,
                 max(95, int(np.ptp(visible_bounds, axis=0).max()*.66)))
    left = int(np.clip(center[0]-radius, 0, width-2*radius))
    top = int(np.clip(center[1]-radius, 0, height-2*radius))
    crop = (left, top, left+2*radius, top+2*radius)
    events = {event['event']: event for event in report['events']}
    # Earlier recorders open both encoders immediately after the Home ACK.
    video_epoch = report.get('video_wall_epoch_s', events['home_controls']['wall'])
    placed_at = events['physical cylinder placed']['wall']-video_epoch
    finish_at = mesh_at + 2.
    decoder = subprocess.Popen(
        ['ffmpeg', '-loglevel', 'error', '-threads', '2', '-i', str(original),
         '-t', f'{finish_at:.2f}', '-vf', 'fps=10',
         '-pix_fmt', 'bgr24', '-f', 'rawvideo', '-threads', '1', '-'],
        stdout=subprocess.PIPE)
    result = args.run/'cylinder-scan-overlay.mp4'
    encoder = subprocess.Popen(
        ['ffmpeg', '-loglevel', 'error', '-n', '-f', 'rawvideo', '-pix_fmt', 'bgr24',
         '-s', f'{width}x{height}', '-r', '10', '-i', '-', '-an', '-threads', '2',
         '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '19', '-pix_fmt', 'yuv420p',
         '-movflags', '+faststart', str(result)], stdin=subprocess.PIPE)
    stages_shown = set()
    last_frame = None
    try:
        for index in range(int(finish_at*10)+1):
            packet = decoder.stdout.read(width*height*3)
            if len(packet) != width*height*3:
                break
            t = index/10
            if t < placed_at-.45:
                continue
            frame = np.frombuffer(packet, np.uint8).reshape(shape)
            views = sum(t >= s for s in view_at)
            completed = t >= mesh_at
            stage = len(captures)+1 if completed else views
            if stage in stages_shown and not completed and index % 3 and t > placed_at+2.:
                continue
            if completed:
                rendered = blend(frame, final, .42)
                caption = 'AdaPoinTr + Poisson mesh'
                points = report['scan']['predicted_points']
                detail = f'{points:,} predicted points | mesh replaces raw views'
            elif views:
                rendered = blend(frame, raw[views-1], .58)
                caption = f'Raw RGB-D | view {views} of {len(captures)}'
                detail = f'{sum(len(c) for c in captures[:views]):,} measured samples | accumulated'
            else:
                rendered = frame.copy()
                caption = f"D100 fixture | initial x = {report['fixture_sim_placement_only'][0]:.2f} m"
                detail = 'Go2 approach and scan preparation'
            if stage:
                inset_size = min(height//2, width//3)
                # Use the same unshifted projection for both the overview and crop.
                inset = fit_crop(rendered, (inset_size, inset_size), crop)
                if completed and stage not in stages_shown:
                    cv2.imwrite(str(args.run/'mesh-overlay.png'), inset)
                left = width-inset_size-22 if center[0]<width/2 else 22
                top = height-inset_size-22
                cv2.rectangle(rendered, (left-2, top-2), (left+inset_size+1, top+inset_size+1),
                              (226, 226, 226), 2)
                rendered[top:top+inset_size, left:left+inset_size] = inset
            cv2.rectangle(rendered, (0,0), (width,88), (23,27,33), -1)
            cv2.putText(rendered, caption, (27,36), cv2.FONT_HERSHEY_SIMPLEX, .87,
                        (250,250,250), 2, cv2.LINE_AA)
            cv2.putText(rendered, detail, (27,66), cv2.FONT_HERSHEY_SIMPLEX, .57,
                        (197,215,226), 1, cv2.LINE_AA)
            encoder.stdin.write(rendered.tobytes())
            stages_shown.add(stage)
            last_frame = rendered
        if len(captures)+1 not in stages_shown:
            raise ValueError('observer recording never reached the mesh milestone')
        for _ in range(38):
            encoder.stdin.write(last_frame.tobytes())
    finally:
        decoder.stdout.close()
        decode_status = decoder.wait()
        encoder.stdin.close()
        status = encoder.wait()
    if decode_status or status:
        raise RuntimeError('overlay video decoding or encoding failed')


if __name__ == '__main__':
    main()
