"""Compare two actual Genesis captures and the sensor input. No map synthesis."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory

import cv2
import numpy as np


W, H, FPS = 1536, 864, 24
INK = (28, 20, 14)
AQUA = (191, 222, 75)
GOLD = (87, 186, 255)
WHITE = (244, 245, 240)


def load(source, root):
    revision = hashlib.sha256((root/'world-07/bundle/scene.json').read_bytes()).hexdigest()
    digest = json.loads((root/'rgbd-verified/report.json').read_text())['sensor_digest']
    groups = {}
    for name in ['base', 'combined', 'arm']:
        folder = source / ('render-' + name)
        r = json.loads((folder/'render.json').read_text())
        if (r['revision'] != revision or r['sensor_digest'] != digest or r['shot'] != name
                or r['capture'] != 'Genesis camera.render' or r['preview'] or r['physics']
                or r['fps'] != FPS or r['genesis'] != '1.4.1'):
            raise ValueError('mismatched Genesis replay')
        expected = [('arm', 120)] if name == 'arm' else [('mouth', 72), ('eye', 120)]
        files = [f'{part}-{i:04d}.jpg' for part, count in expected for i in range(count)]
        if files != [item['frame'] for item in r['records']]:
            raise ValueError('missing frames or wrong order')
        for item in r['records']:
            path = folder/item['frame']
            if hashlib.sha256(path.read_bytes()).hexdigest() != item['sha256']:
                raise ValueError('frame digest differs')
        groups[name] = r['records']
    for left, right in zip(groups['base'], groups['combined']):
        if any(left[k] != right[k] for k in ('pos', 'lookat', 'dx_m')):
            raise ValueError('unpaired viewpoint')
    if [r['dx_m'] for r in groups['arm']] != [r['dx_m'] for r in groups['combined'][72:]]:
        raise ValueError('arm and wrist motion disagree')
    return groups


def captions(path):
    font = str(path.resolve(strict=True))
    if not re.fullmatch(r'[\w./ -]+', font):
        raise ValueError('invalid font path')
    labels = []

    def text(x, y, s, size=27, c='F1F5F4', a=0, b=359):
        labels.append(f"drawtext=fontfile='{font}':text='{s}':expansion=none:"
                      f"x={x}:y={y}-th/2:fontsize={size}:fontcolor=0x{c}:enable='between(n,{a},{b})'")

    text(48, 49, 'ELESiM     /     GENESIS  1.4.1', 22, '55DEC0')
    text('1488-tw', 49, '직선 관 실험     ·     합성 관측     /     24 fps', 22, 'B6C5D1')
    text(48, 117, '라이다 사각에 손목 카메라가 본 표면을 더하면', 40, a=0, b=95)
    text(48, 207, '01    Go2 라이다', 27, 'B6C5D1', 0, 95)
    text(780, 207, '02    Go2 라이다  +  ZED Mini RGB-D', 27, '55DEC0', 0, 95)
    text(48, 710, '같은 경로에서 본 입구입니다. 오른쪽 관 끝에 빨간 원이 보입니다.', 30, a=0, b=95)
    text(48, 775, '회색은 색 정보가 없는 표면이고, 짙은 남색은 복원한 표면이 없는 배경입니다.', 24, 'B6C5D1', 0, 95)
    text(48, 117, '팔을 편 채 13 cm 직선 전진', 40, a=96, b=215)
    text(48, 794, '팔 모델에 합성 관절 경로를 재생했습니다. 접촉과 순응제어는 시험하지 않았습니다.', 24, 'B6C5D1', 96, 215)
    text(48, 117, '손목 시점에서 본 관 내부', 40, a=216)
    text(48, 187, '입력    /    합성 카메라 영상  ·  4 Hz', 25, 'B6C5D1', 216)
    text(780, 187, '출력    /    Genesis가 렌더한 최종 지도', 25, '55DEC0', 216)
    text(48, 794, '색 띠와 끝판이 복원됐습니다. 천장과 벽에서 근거가 부족한 부분은 비워 뒀습니다.', 25, 'B6C5D1', 216)
    return ','.join(labels)


def frame(path):
    image = cv2.imread(str(path))
    if image is None or image.shape != (720, 1280, 3):
        raise ValueError(f'invalid rendered frame {path}')
    return image


def put(canvas, x, y, picture, w, h):
    canvas[y:y+h, x:x+w] = cv2.resize(picture, (w, h),
        interpolation=cv2.INTER_AREA if h < picture.shape[0] else cv2.INTER_LINEAR)


def pages(root, source, groups):
    # Synchronize the held 4 Hz input frames to the estimated optical trajectory.
    # Only the viewer camera path is interpolated. The surface remains fixed.
    for n in range(360):
        page = np.full((H, W, 3), INK, dtype=np.uint8)
        page[75:77, 48:-48] = (61, 48, 36)
        if n < 96:
            i = min(71, max(0, n-6))
            for x, name in [(48, 'base'), (780, 'combined')]:
                raw = frame(source/f'render-{name}/mouth-{i:04d}.jpg')
                put(page, x, 242, raw, 708, 398)
        elif n < 216:
            i = n-96
            raw = frame(source/f'render-arm/arm-{i:04d}.jpg')
            put(page, 48, 165, raw, 1040, 585)
            # A second Genesis camera follows the optical centre with a fixed
            # 180 degree display rotation, excluding the exterior CAD overlay.
            eye = frame(source/f'render-combined/eye-{i:04d}.jpg')
            put(page, 1112, 238, eye, 376, 212)
            cv2.putText(page, 'WRIST  /  GENESIS', (1112, 215), 0, .65, AQUA, 1, cv2.LINE_AA)
            dx = 1000*groups['arm'][i]['dx_m']
            cv2.putText(page, 'LINEAR', (1112, 542), 0, .70, GOLD, 2, cv2.LINE_AA)
            cv2.putText(page, f'{dx:05.1f} mm', (1112, 602), 0, 1.42, WHITE, 2, cv2.LINE_AA)
            page[637:644, 1112:1488] = (69, 57, 47)
            page[637:644, 1112:1112+round(376*dx/130)] = GOLD
            cv2.putText(page, '0', (1112, 686), 0, .65, WHITE, 1, cv2.LINE_AA)
            cv2.putText(page, '130 mm', (1401, 686), 0, .65, WHITE, 1, cv2.LINE_AA)
        else:
            i = min(119, n-216)
            sample = int(np.floor(i*20/119))
            raw = cv2.imread(str(root/'rgbd-verified/photos'/f'{sample}.png'))
            if raw is None or raw.shape != (240, 320, 3):
                raise ValueError('missing sensor input')
            eye = frame(source/f'render-combined/eye-{i:04d}.jpg')
            put(page, 48, 219, cv2.rotate(raw, cv2.ROTATE_180), 708, 531)
            put(page, 780, 219, eye[:, 160:1120], 708, 531)
        page[854:, :round(W*(n+1)/360)] = AQUA
        yield page


def movie(source, output, font):
    if output.exists() or output.suffix != '.mp4':
        raise ValueError('use a fresh .mp4 output')
    root = source.parent
    groups = load(source, root)
    cv2.setNumThreads(1)
    with TemporaryDirectory(dir=output.parent) as folder:
        staged = Path(folder)/'movie.mp4'
        args = ['ffmpeg', '-v', 'error', '-f', 'rawvideo', '-pixel_format', 'bgr24',
                '-video_size', f'{W}x{H}', '-framerate', str(FPS), '-i', 'pipe:0',
                '-filter_threads', '2', '-vf', captions(font), '-an', '-c:v', 'libx264',
                '-threads', '4', '-preset', 'fast', '-crf', '16', '-pix_fmt', 'yuv420p',
                '-movflags', '+faststart', str(staged)]
        with subprocess.Popen(args, stdin=subprocess.PIPE) as writer:
            for page in pages(root, source, groups):
                writer.stdin.write(page.tobytes())
            writer.stdin.close()
            if writer.wait():
                raise RuntimeError('failed to encode video')
        os.link(staged, output)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--font', type=Path, required=True)
    movie(**vars(parser.parse_args()))
