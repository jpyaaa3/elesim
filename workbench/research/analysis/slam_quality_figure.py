"""Plot independent LiDAR and wrist filter comparisons for the harsh vent fixture.

Run python3 -m workbench.research.analysis.slam_quality_figure ROOT OUTPUT.png --font FONT.ttf
Requires local FFmpeg with drawtext. No photographs, model or network access.
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import re
import subprocess

import cv2
import numpy as np

from .slam_pipe_score import (
    _LOCAL, _aligned, _check_parent, _document, _interior_distance, _layer, score,
)
from .slam_score import _ESTIMATE, _TRUTH, _distance, _load, _poses


WIDTH, HEIGHT = 1920, 1640
DARK, PANEL, GRAPH, GRID = "0C151D", "162531", "101C26", "293C4A"
WHITE, DIM, WALL = "EBF4F6", "ADC5D3", "475C6A"
INLIER, ERROR, MINT = "48C5FB", "FFAE5E", "78E5C6"


def _color(code):
    return tuple(bytes.fromhex(code))


class Figure:
    """Keep point locations in native output pixels, rendering type separately."""

    def __init__(self, font):
        self.rgb = np.full((HEIGHT, WIDTH, 3), _color(DARK), np.uint8)
        self.font = str(font.resolve(strict=True))
        if not re.fullmatch(r"[\w./ -]+", self.font):
            raise ValueError("unsupported font path")
        self.labels = []

    def text(self, x, y, value, size=23, color=WHITE, align="left"):
        delta = {"left": "", "right": "-tw", "center": "-tw/2"}[align]
        self.labels.append(f"drawtext=fontfile='{self.font}':text='{value}':expansion=none:"
                           f"x={x}{delta}:y={y}-th/2:fontsize={size}:fontcolor=0x{color}")

    def rect(self, x, y, width, height, color):
        self.rgb[y:y+height, x:x+width] = _color(color)

    def save(self, path):
        if path.suffix.lower() != ".png":
            raise ValueError("expected fresh PNG path")
        command = ["ffmpeg", "-v", "error", "-f", "rawvideo", "-pixel_format", "rgb24",
                   "-video_size", f"{WIDTH}x{HEIGHT}", "-i", "pipe:0", "-filter_threads", "1",
                   "-vf", ",".join(self.labels), "-frames:v", "1", "-c:v", "png",
                   "-f", "image2pipe", "pipe:1"]
        result = subprocess.run(command, input=self.rgb.tobytes(), stdout=subprocess.PIPE, check=True)
        if not result.stdout.startswith(b"\x89PNG"):
            raise ValueError("missing figure")
        with path.open("xb") as handle:
            handle.write(result.stdout)


def _projection(fig, x, y, points, error, boxes, *, side):
    """True-scale orthographic sections. No fits, interpolation or depth filling."""
    # Show the actual opening in the reference wall with a central section.
    # Point samples are projected through the stated interval in each plot.
    vertical = 2 if side else 1
    x0, x1, y0, y1 = (100, 240, 0, 50) if side else (40, 160, -30, 30)
    scale = 756 / (x1-x0)
    w, h = 756, round((y1-y0)*scale)
    x, y = x+75, y+84
    fig.rect(x, y, w+1, h+1, GRAPH)
    for i in range(x0, x1+1, 20):
        col = x + round((i-x0)*scale)
        fig.rect(col, y, 1, h, GRID)
        fig.text(col, y+h+26, i, 19, DIM, "center")
    for i in range(y0, y1+1, 10):
        row = y + round((y1-i)*scale)
        fig.rect(x, row, w+1, 1, GRID)
        fig.text(x-15, row, i, 19, DIM, "right")
    fig.text(x-41, y-26, "Z" if side else "Y", 21, WHITE, "center")
    fig.text(x+w+40, y+h+26, "X", 21)

    def xy(p):
        uv = np.column_stack((p[:, 0]*100-x0, y1-p[:, vertical]*100))
        return np.rint(uv*scale).astype(np.int32)

    canvas = fig.rgb[y:y+h+1, x:x+w+1]
    depth = 1 if side else 2
    cut = 0. if side else .20
    for box in boxes[1:]:  # The first box bounds the room itself.
        if box[0, depth] <= cut <= box[1, depth]:
            a, b = xy(box)
            cv2.rectangle(canvas, tuple(a), tuple(b), _color(WALL), -1)

    inside = np.ones(len(points), bool) if side else (points[:, 2] >= .08) & (points[:, 2] <= .32)
    pixels = xy(points)
    inside &= ((pixels >= 0) & (pixels <= (w, h))).all(1)
    if side and not inside.all():
        raise ValueError("wrist points outside the review window")
    for mask, code in ((~error, INLIER), (error, ERROR)):
        for p in pixels[inside & mask]:
            cv2.circle(canvas, tuple(p), 2 if side else 3, _color(code), -1, cv2.LINE_AA)


def _lidar(fig, root, params, truth, after):
    folder, state = ("supported", "stable") if after else ("lidar", "raw")
    meta = _document(root / folder / "report.json")
    parent = root / folder / "estimate.npz"
    data = _load(parent, _ESTIMATE)
    world = _document(root / f"world-{state}" / "report.json")
    rays = _document(root / f"aperture-{state}.json")
    if (world["sensor_digest"] != params["sensors"] or meta["sensor_digest"] != params["sensors"]
            or world["input_sha256"]["estimate.npz"] != hashlib.sha256(parent.read_bytes()).hexdigest()
            or rays["revision"] != world["revision"] or meta["voxel_m"] != .04
            or meta.get("min_scans", 1) != (3 if after else 1)):
        raise ValueError("mismatched LiDAR map or aperture report")
    poses = _poses(data["bodies"], len(data["seq"]))
    align = truth["bodies"][data["seq"][0]] @ np.linalg.inv(poses[0])
    points = data["points"] @ align[:3, :3].T + align[:3, 3]
    error = _distance(points, truth["boxes"]) > .02
    x, y = (978 if after else 38), 191
    fig.rect(x, y, 904, 651, PANEL)
    fig.text(x+26, y+34, "같은 4 cm 칸을 3프레임 이상 관측" if after else "프레임 수 제한 없이 누적", 27)
    fig.text(x+880, y+34, f"전체 지도  {len(points):,}점", 22, DIM, "right")
    _projection(fig, x, y, points, error, truth["boxes"], side=False)
    fig.rect(x+24, y+511, 856, 1, GRID)
    for dx, heading in ((30, "입구 차단 검사"), (405, "검사선 수"), (627, "시각 메시 차단"), (867, "충돌 메시 차단")):
        fig.text(x+dx, y+537, heading, 19, DIM, "left" if dx == 30 else "right")
    for row, (name, total, hits) in enumerate((
            ("가장자리 2 cm 제외", "core_rays", "core_blocked"),
            ("입구 전체", "aperture_rays", "blocked"))):
        yy = y+578+row*42
        fig.text(x+30, yy, name, 22)
        fig.text(x+405, yy, f"{rays['visual'][total]:,}", 22, WHITE, "right")
        for dx, key in ((627, "visual"), (867, "collision")):
            if rays[key][total] != rays["visual"][total] or rays[key]["pitch_m"] != .005:
                raise ValueError("inconsistent aperture test grid")
            n = rays[key][hits]
            fig.text(x+dx, yy, n, 25, ERROR if n else MINT, "right")
    return data


def _wrist(fig, root, truth, lidar, after):
    name = "rgbd-verified" if after else "rgbd"
    params, report = _check_parent(root, root/name)
    layer = _layer(root/name/"inspection.npz", _LOCAL)
    _, points, _ = _aligned(truth, lidar, layer)
    recorded = _document(root/f"score-{name}.json")
    if (report.get("verify_depth", False) != after or recorded["added"] != len(points)
            or recorded["mode"] != "rgbd" or recorded["sensor_digest"] != params["sensors"]):
        raise ValueError("inconsistent wrist verification or scores")
    calculated = score(root, root/name)["measurements"]
    distance = _interior_distance(points, params["duct_bounds_m"])
    x, y = (978 if after else 38), 946
    fig.rect(x, y, 904, 550, PANEL)
    fig.text(x+26, y+34, "깊이 재투영 검증 추가" if after else "기본 채택 조건", 27)
    fig.text(x+880, y+34, f"보완점  {len(points):,}개", 22, DIM, "right")
    _projection(fig, x, y, points, distance > .02, truth["boxes"], side=True)
    fig.rect(x+24, y+405, 856, 1, GRID)
    for dx, heading in ((30, "거리 허용치"), (471, "잘못된 보완점 수와 비율"), (867, "손목만 볼 수 있는 면적의 관측률")):
        fig.text(x+dx, y+431, heading, 19, DIM, "left" if dx == 30 else "right")
    for row, cm in enumerate((2, 1)):
        m = recorded["measurements"][f"{cm}cm"]
        reference = calculated[f"{cm}cm"]
        false = m["false_supplemental"]
        observed = m["coverage"]["wrist_only"]["combined_fraction"]
        if (false["count"] != int(np.count_nonzero(distance > cm/100))
                or not np.isclose(false["fraction"], reference["false_supplemental"]["fraction"])
                or not np.isclose(observed, reference["coverage"]["wrist_only"]["combined_fraction"])):
            raise ValueError("wrist metrics disagree with the plotted points")
        yy = y+474+row*42
        fig.text(x+30, yy, f"{cm} cm", 22)
        fig.text(x+315, yy, f"{false['count']:,}개", 22, WHITE, "right")
        fig.text(x+471, yy, f"{false['fraction']:.2%}", 25, ERROR, "right")
        fig.text(x+867, yy, f"{observed:.2%}", 25, INLIER, "right")


def render(root, output, font):
    params = _document(root/"evaluation/parameters.json")
    if (params["case"] != "pipe" or params["degradation"]["profile"] != "harsh"
            or not np.allclose(params["duct_bounds_m"], [[.82, -.17, .08], [2.12, .17, .32]])):
        raise ValueError("expected the harsh synthetic duct test")
    truth = _load(root/"evaluation/truth.npz", _TRUTH, {"K", "image_shape"})
    fig = Figure(font)
    fig.text(39, 48, "배관 지도에서 줄어든 오차와 남은 빈틈", 43)
    fig.text(41, 99, "합성 실험   /   강한 센서 잡음과 결측   /   정지한 Go2와 손목 카메라의 직선 이동", 22, DIM)
    for x, code, label in ((1060, INLIER, "기준면까지 2 cm 이내"),
                           (1408, ERROR, "2 cm 초과"), (1632, WALL, "기준 형상 단면")):
        fig.rect(x, 61, 19, 19, code)
        fig.text(x+33, 70, label, 22)
    fig.text(40, 154, "A    본체 라이다로 본 배관 입구", 30, MINT)
    fig.text(1880, 154, "위에서 본 점군   ·   높이 Z 8~32 cm   ·   X 전방, Y 좌측   ·   단위 cm", 22, DIM, "right")
    raw = _lidar(fig, root, params, truth, False)
    _lidar(fig, root, params, truth, True)
    fig.text(40, 881, "B    손목 RGB-D로 보완한 배관 내부", 30, MINT)
    fig.text(1880, 881, "옆에서 본 보완점 전체   ·   X 전방, Z 위쪽   ·   단위 cm", 22, DIM, "right")
    fig.text(41, 920, "두 경우 모두 A의 왼쪽 지도를 사용했습니다. 오른쪽은 보완점을 각 깊이 영상에 재투영해 3회 이상, 유효 관측의 과반수와 일치한 점만 남겼습니다.", 21, DIM)
    for after in (False, True):
        _wrist(fig, root, truth, raw, after)
    fig.text(40, 1532, "입구 차단은 전방으로 5 mm 간격의 검사선을 쏘아 계산했습니다. 색은 라이다의 경우 장면 표면까지, 손목의 경우 배관 내벽까지의 거리를 나타냅니다.", 21)
    fig.text(40, 1572, "관측률은 라이다가 볼 수 없는 손목 가시 영역에서 결합 지도가 허용 거리 안으로 관측한 면적의 비율입니다. 각 점은 실험 좌표에 보간 없이 표시했습니다.", 21, DIM)
    fig.text(40, 1612, "이상적인 라이다 각도 배열에 가상 잡음을 적용했습니다. 실제 장비 성능은 검증하지 않았습니다.", 21, DIM)
    fig.save(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--font", type=Path, required=True)
    args = parser.parse_args()
    render(args.root, args.output, args.font)
