"""Present paired Genesis sensor frames and the live Pilot map without interpolation."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory

import cv2
import numpy as np


W, H = 1440, 900
INK = (27, 20, 13)
PANEL = (42, 32, 21)
WHITE = (245, 243, 239)
TEAL = (193, 222, 72)
GOLD = (88, 184, 253)
SLATE = (180, 161, 135)
AA = cv2.LINE_AA
SCALE = 176


def _captions(font, switch):
    path = str(font.resolve(strict=True))
    if not re.fullmatch(r'[\w./ -]+', path):
        raise ValueError("unsupported font path")
    labels = []

    def label(x, y, title, size=23, color="EEF4F5", enable=None):
        value = (f"drawtext=fontfile='{path}':text='{title}':expansion=none:"
                 f"x={x}:y={y}-th/2:fontsize={size}:fontcolor=0x{color}")
        if enable:
            value += f":enable='{enable}'"
        labels.append(value)

    label(35, 48, 'Go2 본체와 손목 카메라의 분리 추적', 34)
    label(646, 48, '팔만 움직이는 구간', 26, "48DEC1", f"lt(n,{switch})")
    label(646, 48, '본체가 이동하는 구간', 26, "48DEC1", f"gte(n,{switch})")
    label(1052, 49, 'GENESIS    /    SLAM     0.5×', 24, "ADD0DF")
    label(54, 117, '외부 관찰 카메라', 21)
    label(54, 490, '손목 ZED Mini   ·   가상 왼쪽 영상', 21)
    label(660, 117, 'Pilot 실시간 지도', 24)
    label(1195, 117, '위에서 본 점군', 20, "B7CCD9")
    label(691, 710, 'Go2 본체', 22, '48DEC1')
    label(922, 710, '손목 시야', 22, 'FDB858')
    label(661, 783, '본체 변위', 21, 'B7CCD9')
    label(1033, 783, 'LiDAR 수신', 21, 'B7CCD9')
    label(33, 868, '자세를 지정한 모의 실험    /    중력과 접촉 해제    /    카메라 깊이 사용 안 함',
          19, 'B7CCD9')
    return ','.join(labels)


def _xy(points):
    uv = np.asarray(points)[..., :2] * [SCALE, -SCALE] + [993, 433]
    return np.rint(uv).astype(np.int32)


def _map(canvas, state):
    # Only the published preview enters the map. No simulator truth, mesh
    # or future optimized poses are used for this layer.
    for x in np.arange(-2, 2.51, .5):
        for y in np.arange(-1.5, 1.51, .5):
            px, py = _xy([x, y])
            if 660 <= px < 1390:
                cv2.line(canvas, (px-3, py), (px+3, py), (74, 58, 42), 1)
                cv2.line(canvas, (px, py-3), (px, py+3), (74, 58, 42), 1)
    points = np.asarray(state['points'])[:, :3]
    for (x, y), z in zip(_xy(points), points[:, 2]):
        if 650 < x < 1396 and 150 < y < 690:
            color = (119, 89, 63) if z < -.25 else (222, 174, 105)
            cv2.circle(canvas, (x, y), 2, color, -1, AA)
    for key, color in [('camera_pose', GOLD), ('pose', TEAL)]:
        x, y, _, yaw = state[key]
        center = np.array([x, y])
        p = _xy(center)
        if key == 'camera_pose':
            angles = yaw + np.array([-.5, .5])*state['camera_hfov_rad']
            tips = _xy(center + .56*np.stack([np.cos(angles), np.sin(angles)], axis=1))
            overlay = canvas.copy()
            cv2.fillConvexPoly(overlay, np.vstack([p, tips]), GOLD, AA)
            cv2.addWeighted(overlay, .18, canvas, .82, 0, dst=canvas)
            for tip in tips:
                cv2.line(canvas, p, tip, color, 2, AA)
        else:
            path = _xy(np.asarray(state['path']))
            cv2.polylines(canvas, [path], False, WHITE, 4, AA)
            cv2.arrowedLine(canvas, p, _xy(center + .21*np.array([np.cos(yaw), np.sin(yaw)])),
                            color, 3, AA, tipLength=.32)
        cv2.circle(canvas, p, 10, INK, -1, AA)
        cv2.circle(canvas, p, 7, color, -1, AA)
    for x, color in [(670, TEAL), (901, GOLD)]:
        cv2.circle(canvas, (x, 710), 7, color, -1, AA)
    cv2.line(canvas, (1190, 710), (1190+SCALE//2, 710), SLATE, 2, AA)
    _text(canvas, 1291, 717, "0.5 m", .61, SLATE)


def _text(canvas, x, y, text, size, color=WHITE):
    cv2.putText(canvas, text, (x, y), cv2.FONT_HERSHEY_DUPLEX, size, color, 1, AA)


def _frame(folder, state, i, elapsed, total):
    canvas = np.full((H, W, 3), INK, dtype=np.uint8)
    canvas[94:837, 637:1408] = PANEL
    for y, shot in [(94, 'observer'), (467, 'wrist')]:
        canvas[y:y+46, 32:608] = PANEL
        image = cv2.imread(str(folder/shot/f'{i:03}.png'))
        if image is None or image.shape[0]*16 != image.shape[1]*9:
            raise ValueError("missing or mismatched camera frame")
        canvas[y+46:y+370, 32:608] = cv2.resize(image, (576, 324), interpolation=cv2.INTER_AREA)
    _map(canvas, state)
    mm = np.linalg.norm(state['pose'][:3])*1000
    _text(canvas, 788, 796, f"{mm:5.1f} mm", .95, TEAL)
    _text(canvas, 1200, 796, f"{state['frames']:02} / {total}", .95)
    _text(canvas, 1238, 876, f"{elapsed:4.1f} s", .82)
    canvas[836:840, 637:1408] = PANEL
    canvas[836:840, 637:637+round(771*(i+1)/total)] = TEAL
    return canvas


def movie(folder, output, font):
    truth = json.loads((folder/'truth.json').read_text())
    live = json.loads((folder/'live.json').read_text())
    times = np.asarray(truth['t'])
    if (len(live) != len(times) or len(times) < 3 or not np.allclose(np.diff(times), .2)
            or any(s['phase'] != 'tracking' or s['frames'] != i+1 or s['mode'] != 'lidar'
                   or not s.get("camera_pose") or s['rgb_frames'] != i+1 for i, s in enumerate(live))):
        raise ValueError("expected paired 5 Hz capture and live preview")
    repeats = 4
    captions = _captions(font, repeats*(truth['arm_last']+1))
    with TemporaryDirectory(dir=output.parent) as tmp:
        staged = Path(tmp)/'genesis.mp4'
        args = ['ffmpeg', '-v', 'error', '-f', 'rawvideo', '-pixel_format', 'bgr24',
                '-video_size', f'{W}x{H}', '-framerate', '10', '-i', 'pipe:0',
                '-filter_threads', '2', '-vf', captions, '-an', '-c:v', 'libx264',
                '-threads', '4', '-preset', 'fast', '-crf', '15', '-pix_fmt', 'yuv420p',
                '-movflags', '+faststart', str(staged)]
        with subprocess.Popen(args, stdin=subprocess.PIPE) as writer:
            for i, state in enumerate(live):
                frame = _frame(folder, state, i, times[i]-times[0], len(live))
                writer.stdin.write(frame.tobytes()*repeats)
            writer.stdin.close()
            if writer.wait():
                raise RuntimeError('failed to encode paired capture')
        os.link(staged, output)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--font', type=Path, required=True)
    movie(**vars(parser.parse_args()))
