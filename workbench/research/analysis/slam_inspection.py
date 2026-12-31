"""Review body LiDAR and a separate wrist inspection in map M as PNG or silent MP4."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import re
import struct
import subprocess
import tempfile
import zipfile

import cv2
import numpy as np


# OpenCV uses BGR. These category colors are used only for geometry overlays.
BACKGROUND, PANEL, GRID = (27, 20, 12), (42, 32, 21), (58, 45, 30)
WHITE, DIM = (247, 245, 229), (192, 172, 145)
LIDAR, WRIST, ADDED = (246, 182, 67), (140, 155, 139), (73, 182, 255)
WIDTH, HEIGHT = 1800, 1330
MAX_POINTS = 2_000_000
MAX_BYTES = 256 << 20


def _arrays(path, *names):
    """Bound archive expansion and verify NPY headers before allocating arrays."""
    if path.is_symlink() or not path.is_file() or path.stat().st_size > MAX_BYTES:
        raise ValueError("invalid inspection archive")
    with zipfile.ZipFile(path) as archive:
        files = archive.infolist()
        if (len(files) > 64 or len(set(archive.namelist())) != len(files)
                or sum(f.file_size for f in files) > MAX_BYTES):
            raise ValueError("invalid inspection archive size or duplicate fields")
        for name in names:
            if name + ".npy" not in archive.namelist():
                raise ValueError(f"missing inspection array {name}")
            info = archive.getinfo(name + ".npy")
            with archive.open(info) as stream:
                if np.lib.format.read_magic(stream) != (1, 0):
                    raise ValueError("expected numeric NPY v1 arrays")
                shape, _, dtype = np.lib.format.read_array_header_1_0(stream)
                if (dtype.kind not in "biuf" or len(shape) > 3 or any(d < 0 for d in shape)
                        or math.prod(shape) * dtype.itemsize + stream.tell() != info.file_size):
                    raise ValueError(f"invalid inspection array {name}")
    with np.load(path, allow_pickle=False) as archive:
        return [archive[name] for name in names]


def _check(array, shape):
    if (array.shape != shape or array.dtype.kind not in "iuf" or not np.isfinite(array).all()
            or (array.size and (array.min() < -10_000 or array.max() > 10_000))):
        raise ValueError("invalid inspection geometry")


def _poses(array, shape):
    _check(array, shape)
    poses = array.astype(float)
    rotation = poses[..., :3, :3]
    if (not np.allclose(poses[..., 3, :], [0, 0, 0, 1], atol=1e-7, rtol=0)
            or not np.allclose(rotation.swapaxes(-2, -1) @ rotation, np.eye(3), atol=1e-5, rtol=0)
            or np.any(np.linalg.det(rotation) <= 0)):
        raise ValueError("invalid rigid camera or map pose")
    return poses


@dataclass(frozen=True)
class Inspection:
    lidar: np.ndarray
    wrist: np.ndarray
    rgb: np.ndarray
    cameras: np.ndarray
    seq: np.ndarray
    added: np.ndarray

    @classmethod
    def load(cls, result, inspection):
        lidar, = _arrays(result / "estimate.npz", "points")
        points, rgb, cameras, transform, seq, added = _arrays(
            inspection / "inspection.npz", "points", "rgb", "cameras", "map_from_local", "seq", "added")
        if any(p.ndim != 2 or len(p) > MAX_POINTS for p in (lidar, points)) or not len(lidar):
            raise ValueError("invalid point count")
        _check(lidar, (len(lidar), 3))
        _check(points, (len(points), 3))
        if (rgb.shape != points.shape or rgb.dtype != np.uint8 or added.shape != (len(points),)
                or added.dtype != np.bool_):
            raise ValueError("expected per-point RGB8 and boolean acceptance")
        if (seq.ndim != 1 or seq.dtype.kind not in "iu" or not 1 <= len(seq) <= 50_000
                or seq.min() < 0 or seq.max() > 2**63 - 1 or np.any(seq[1:] <= seq[:-1])):
            raise ValueError("invalid inspection sequence")
        transform = _poses(transform, (4, 4))
        cameras = transform @ _poses(cameras, (len(seq), 4, 4))
        wrist = points @ transform[:3, :3].T + transform[:3, 3]
        return cls(lidar.astype(float), wrist, rgb, cameras, seq, added)


def _photo(path):
    if path.is_symlink() or not path.is_file() or not 33 <= path.stat().st_size <= 32 << 20:
        raise ValueError(f"invalid inspection photo {path.name}")
    data = path.read_bytes()
    w, h = struct.unpack_from(">II", data, 16)
    if (data[:16] != b"\x89PNG\r\n\x1a\n\0\0\0\rIHDR" or not 1 <= w <= 8192
            or not 1 <= h <= 8192 or w*h > 16_777_216 or data[24:26] != b"\x08\x02"):
        raise ValueError("expected a bounded RGB8 PNG")
    photo = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if photo is None or photo.shape != (h, w, 3):
        raise ValueError("failed to decode inspection photo")
    return photo


def _label(result, inspection):
    """Use the recorder's mode and parent identity when its report is present."""
    path = inspection / "report.json"
    if not path.exists():
        return "SLAM    /    LOCAL MAP REVIEW"
    if path.is_symlink() or not path.is_file() or path.stat().st_size > 4 << 20:
        raise ValueError("invalid inspection report")
    report = json.loads(path.read_text(encoding="utf-8"))
    parent = report.get("parent_sha256", {}).get("estimate.npz")
    if parent:
        digest = hashlib.sha256()
        with (result / "estimate.npz").open("rb") as stream:
            for block in iter(lambda: stream.read(1 << 20), b""):
                digest.update(block)
        if digest.hexdigest() != parent:
            raise ValueError("inspection belongs to a different parent estimate")
    source = str(report.get("source", ""))
    title = "SYNTHETIC" if source.startswith("synthetic-") else "LOCAL MAP"
    mode = {"rgbd": "RGB-D", "stereo": "STEREO", "photos": "PHOTOS"}.get(report.get("mode"), "REVIEW")
    return f"SLAM    /    {title}    /    {mode}"


def _text(img, text, x, y, size=.65, color=WHITE, *, right=False, weight=1):
    font = cv2.FONT_HERSHEY_SIMPLEX
    if right:
        x -= cv2.getTextSize(text, font, size, weight)[0][0]
    cv2.putText(img, text, (x, y), font, size, color, weight, cv2.LINE_AA)


def _line(img, p, q, color, width=1):
    cv2.line(img, tuple(p), tuple(q), color, width, cv2.LINE_AA)


def _panel(img, x, y, title, note):
    img[y:y+368, x:x+854] = PANEL
    _text(img, title, x+20, y+34, .79, weight=2)
    _text(img, note, x+835, y+33, .57, DIM, right=True)
    return img[y+53:y+354, x+16:x+838]


def _fit(span):
    return min(762 / max(.05, span[0]), 261 / max(.05, span[1]))


def _project(xy, center, scale):
    return np.rint((xy - center) * [scale, -scale] + [411, 150]).astype(np.int32)


def _grid(img, center, scale):
    # Equal distances have equal pixel lengths, including across both detail views.
    base = 10. ** math.floor(math.log10(140 / scale))
    meters = max(i * base for i in (1, 2, 5) if i * base * scale <= 140.00001)
    step = meters * scale
    h, w = img.shape[:2]
    x, y = _project(np.zeros(2), center, scale)
    for i in np.arange(x % step, w, step):
        cv2.line(img, (round(i), 0), (round(i), h), GRID)
    for i in np.arange(y % step, h, step):
        cv2.line(img, (0, round(i)), (w, round(i)), GRID)
    return round(step), f"{meters:g} m" if meters >= 1 else f"{100*meters:g} cm"


def _scale_bar(img, step, label):
    x = img.shape[1] - step - 16
    cv2.rectangle(img, (x-10, 246), (img.shape[1]-5, 298), PANEL, -1)
    _text(img, label, x, 268, .55)
    _line(img, (x, 282), (x+step, 282), WHITE, 2)
    for i in (x, x+step):
        _line(img, (i, 277), (i, 287), WHITE, 2)


def _dots(img, xy, color, radius):
    if not len(xy):
        return
    x, y = xy.T
    mask = np.zeros(img.shape[:2], np.uint8)
    valid = (x >= 0) & (x < mask.shape[1]) & (y >= 0) & (y < mask.shape[0])
    mask[y[valid], x[valid]] = 1
    if radius:
        mask = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*radius+1,)*2))
    img[mask > 0] = color


def _camera_axes(img, poses, basis, center, scale):
    # Use individual viewing directions. Connecting nonadjacent recorded poses
    # would imply a measured path through a tracking interruption.
    samples = poses[np.linspace(0, len(poses)-1, min(12, len(poses)), dtype=int)]
    xy = _project(samples[:, :3, 3] @ basis, center, scale)
    directions = (samples[:, :3, 2] @ basis) * [33, -33]
    arrows = []
    for p, direction in zip(xy, directions):
        end = p + np.rint(direction).astype(np.int32)
        if any(np.linalg.norm(p-a) < 42 and np.linalg.norm(end-b) < 42 for a, b in arrows):
            continue
        arrows.append((p, end))
        for color, width in ((BACKGROUND, 5), (WHITE, 2)):
            cv2.arrowedLine(img, tuple(p), tuple(end), color, width, cv2.LINE_AA, tipLength=.3)
            cv2.circle(img, tuple(p), width, color, -1, cv2.LINE_AA)


def _overlap(panel, data, lidar, axes, center, scale):
    basis = np.eye(3)[:, axes]
    bar = _grid(panel, center, scale)
    xy = _project(data.wrist[:, axes], center, scale)
    _dots(panel, xy[~data.added], WRIST, 1)
    _dots(panel, xy[data.added], ADDED, 1)
    # Measured LiDAR retains priority at coincident projected pixels.
    _dots(panel, _project(lidar[:, axes], center, scale), LIDAR, 2)
    _camera_axes(panel, data.cameras, basis, center, scale)
    _scale_bar(panel, *bar)


def _overview(panel, data, low, high):
    a = np.minimum(low, data.lidar.min(0))[:2]
    b = np.maximum(high, data.lidar.max(0))[:2]
    center, scale = (a+b)/2, _fit(b-a)
    bar = _grid(panel, center, scale)
    _dots(panel, _project(data.lidar[:, :2], center, scale), LIDAR, 1)
    p, q = _project(np.array([low[:2], high[:2]]), center, scale)
    cv2.rectangle(panel, tuple(p), tuple(q), BACKGROUND, 5)
    cv2.rectangle(panel, tuple(p), tuple(q), ADDED, 2)
    _camera_axes(panel, data.cameras, np.eye(3)[:, :2], center, scale)
    _scale_bar(panel, *bar)


def _rgb_cloud(panel, data):
    forward = data.cameras[0, :3, 2]
    up = np.eye(3)[2] if abs(forward[2]) < .95 else -data.cameras[0, :3, 1]
    side = np.cross(forward, up)
    side /= np.linalg.norm(side)
    view = .65 * forward - .74 * side - .34 * up
    view /= np.linalg.norm(view)
    right = np.cross(view, up)
    right /= np.linalg.norm(right)
    basis = np.column_stack([right, np.cross(right, view)])
    xyz = np.vstack((data.wrist, data.cameras[:, :3, 3]))
    projected = xyz @ basis
    center = (projected.min(0) + projected.max(0)) / 2
    scale = _fit(np.ptp(projected, axis=0))
    bar = _grid(panel, center, scale)
    if len(data.wrist):
        # Depth-test the point splats so an obscured sample cannot overwrite
        # the nearer RGB observation merely because it appeared later.
        xy = _project(projected[:len(data.wrist)], center, scale)
        depth = data.wrist @ view
        depth_buffer = np.full(panel.shape[:2], np.inf)
        splat = ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1))
        for dx, dy in splat:
            x, y = xy[:, 0] + dx, xy[:, 1] + dy
            np.minimum.at(depth_buffer, (y, x), depth)
        for dx, dy in splat:
            x, y = xy[:, 0] + dx, xy[:, 1] + dy
            visible = depth_buffer[y, x] == depth
            panel[y[visible], x[visible]] = data.rgb[visible, ::-1]
    _camera_axes(panel, data.cameras, basis, center, scale)
    _scale_bar(panel, *bar)


def _photos(page, folder, seq):
    selected = seq[np.linspace(0, len(seq)-1, min(4, len(seq)), dtype=int)]
    slot = 1740 // len(selected)
    for k, number in enumerate(selected):
        image = _photo(folder / f"{int(number)}.png")
        h, w = image.shape[:2]
        factor = min((slot-18)/w, 266/h)
        size = max(1, round(w*factor)), max(1, round(h*factor))
        resized = cv2.resize(image, size, interpolation=cv2.INTER_AREA if factor < 1 else cv2.INTER_LINEAR)
        x = 30 + slot*k + (slot-size[0])//2
        y = 1003 + (266-size[1])//2
        page[y:y+size[1], x:x+size[0]] = resized
        _text(page, f"FRAME  {int(number)}", x, 1298, .56, DIM)


def render(result: Path, inspection: Path, output: Path) -> None:
    """Write a fresh review PNG. All coordinates and distances are metric."""
    if output.suffix.lower() != ".png":
        raise ValueError("expected PNG output")
    data = Inspection.load(result, inspection)
    page = np.full((HEIGHT, WIDTH, 3), BACKGROUND, np.uint8)
    _text(page, _label(result, inspection), 36, 36, .57, LIDAR, weight=2)
    _text(page, "Wrist inspection", 34, 86, 1.38, weight=2)
    for x, title, count, color in (
            (855, "BODY LIDAR", len(data.lidar), LIDAR), (1160, "WRIST POINTS", len(data.wrist), WHITE),
            (1480, "ADDED BEHIND OCCLUSION", int(data.added.sum()), ADDED),
            (1760, "VIEWS", len(data.seq), WHITE)):
        _text(page, title, x, 37, .55, DIM, right=True)
        _text(page, f"{count:,}", x, 85, 1.04, color, right=True, weight=2)

    focus = np.vstack((data.wrist, data.cameras[:, :3, 3]))
    low, high = focus.min(0) - .10, focus.max(0) + .10
    _overview(_panel(page, 36, 119, "LiDAR overview", "Map M   /   +X right   +Y up"), data, low, high)
    name = "Wrist point cloud" if len(data.wrist) else "Camera poses only"
    note = "All samples   /   Captured RGB" if len(data.wrist) else "No local geometry"
    _rgb_cloud(_panel(page, 910, 119, name, note), data)

    for x, color, label in ((43, LIDAR, "Body LiDAR"), (315, WRIST, "Wrist context only"),
                            (613, ADDED, "Accepted additions")):
        cv2.circle(page, (x, 519), 6, color, -1, cv2.LINE_AA)
        _text(page, label, x+22, 526, .64)
    cv2.arrowedLine(page, (1064, 522), (1081, 515), WHITE, 2, cv2.LINE_AA, tipLength=.5)
    _text(page, "Camera direction", 1092, 526, .64)
    cv2.rectangle(page, (1453, 512), (1469, 525), ADDED, 2)
    _text(page, "Detail bounds", 1482, 526, .64)

    local = data.lidar[np.all((data.lidar >= low) & (data.lidar <= high), axis=1)]
    horizontal = int(np.argmax(np.abs(data.cameras[0, :2, 2])))
    top, side = [0, 1], [horizontal, 2]
    scale = min(_fit((high-low)[axes]) for axes in (top, side))
    for x, title, axes in ((36, "Top projection", top), (910, "Side projection", side)):
        a, b = ("XYZ"[i] for i in axes)
        panel = _panel(page, x, 551, title, f"Map M   /   +{a} right   +{b} up")
        _overlap(panel, data, local, axes, ((low+high)/2)[axes], scale)

    _text(page, "Wrist photos", 36, 972, .84, weight=2)
    _text(page, "Original capture orientation   /   Selected recorded frames", 1763, 972, .61, DIM, right=True)
    _photos(page, inspection / "photos", data.seq)
    ok, encoded = cv2.imencode(".png", page)
    if not ok:
        raise OSError("failed to encode inspection review")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("xb") as stream:
        stream.write(encoded.tobytes())


def _frusta(poses, matrices, width, height):
    """Project each recorded optical frame to an illustrative 12 cm plane."""
    _check(matrices, (len(poses), 3, 3))
    if (np.any(matrices[:, (0, 1), (0, 1)] <= 1)
            or not np.allclose(matrices[:, 2], [0, 0, 1], atol=1e-7, rtol=0)
            or np.any(np.linalg.cond(matrices.astype(float)) > 1e6)):
        raise ValueError("invalid inspection intrinsics")
    pixels = np.array([[0., 0., 1.], [width-1, 0., 1.],
                       [width-1, height-1, 1.], [0., height-1, 1.]])
    rays = pixels @ np.linalg.inv(matrices.astype(float)).swapaxes(1, 2)
    return poses[:, None, :3, 3] + .12 * rays @ poses[:, :3, :3].swapaxes(1, 2)


def _detail(panel, data, corners, axes):
    positions = data.cameras[:, :3, 3]
    bounds = np.vstack((positions, corners.reshape(-1, 3)))[:, axes]
    center = (bounds.min(0) + bounds.max(0)) / 2
    extent = np.ptp(bounds, axis=0) + [.10, .028]
    scale = min(730 / extent[0], 225 / extent[1])
    bar = _grid(panel, center, scale)
    _dots(panel, _project(data.wrist[data.added][:, axes], center, scale), ADDED, 2)
    _dots(panel, _project(data.lidar[:, axes], center, scale), LIDAR, 2)
    _scale_bar(panel, *bar)
    tips = positions + .12 * data.cameras[:, :3, 2]
    return tuple(_project(rows[..., axes], center, scale) for rows in (positions, corners, tips))


def _pose_overlay(panel, projection, index, seq):
    track, corners, tips = projection
    p, tip = track[index], tips[index]
    hull = cv2.convexHull(np.vstack((p, corners[index])))
    overlay = panel.copy()
    cv2.fillConvexPoly(overlay, hull, WHITE, cv2.LINE_AA)
    cv2.addWeighted(overlay, .12, panel, .88, 0., dst=panel)
    cv2.polylines(panel, [hull], True, WHITE, 1, cv2.LINE_AA)
    for color, width in ((BACKGROUND, 7), ((179, 235, 62), 3)):
        for j in range(index):
            if seq[j+1] - seq[j] == 1:
                _line(panel, track[j], track[j+1], color, width)
    for color, width in ((BACKGROUND, 5), (WHITE, 2)):
        cv2.arrowedLine(panel, tuple(p), tuple(tip), color, width, cv2.LINE_AA, tipLength=.065)
    for radius, color in ((11, BACKGROUND), (8, WHITE), (5, (179, 235, 62))):
        cv2.circle(panel, tuple(p), radius, color, -1, cv2.LINE_AA)


def _movie_frames(data, folder, label, stamps, matrices):
    first = _photo(folder / f"{int(data.seq[0])}.png")
    h, w = first.shape[:2]
    factor = min(652/w, 489/h)
    size = max(1, round(w*factor)), max(1, round(h*factor))
    corners = _frusta(data.cameras, matrices, w, h)
    base = np.full((900, 1600, 3), BACKGROUND, np.uint8)
    _text(base, label, 30, 36, .58, LIDAR, weight=2)
    _text(base, "Wrist inspection", 28, 80, 1.22, weight=2)
    for x, color, title in ((760, LIDAR, "Body LiDAR"), (1010, ADDED, "Wrist additions"),
                            (1322, WHITE, "Camera view")):
        cv2.circle(base, (x, 61), 6, color, -1, cv2.LINE_AA)
        _text(base, title, x+18, 68, .68)
    base[104:800, 28:712] = PANEL
    _text(base, "Recorded wrist view", 45, 141, .79, weight=2)
    _text(base, "Motion from start", 45, 689, .62, DIM)
    horizontal = int(np.argmax(np.abs(data.cameras[0, :2, 2])))
    projections = []
    for y, title, axes in ((104, "Top", [0, 1]), (460, "Side", [horizontal, 2])):
        a, b = ("XYZ"[i] for i in axes)
        base[y:y+340, 732:1572] = PANEL
        _text(base, f"Final map   /   {title}", 748, y+34, .76, weight=2)
        _text(base, f"+{a} right   +{b} up", 1554, y+34, .54, DIM, right=True)
        window = np.s_[y+47:y+340, 741:1563]
        projections.append((window, _detail(base[window], data, corners, axes)))
    _text(base, "12 cm view cone   /   0.5x playback", 30, 869, .62, DIM)
    duration = stamps[-1]-stamps[0]
    ticks = np.rint(525 + 780 * (stamps - stamps[0]) / duration).astype(int)
    _line(base, (525, 862), (1305, 862), GRID, 3)
    for i, number in enumerate(data.seq):
        image = _photo(folder / f"{int(number)}.png") if i else first
        if image.shape != first.shape:
            raise ValueError("changing photo dimensions within one inspection")
        page = base.copy()
        x, y = 370-size[0]//2, 405-size[1]//2
        page[y:y+size[1], x:x+size[0]] = cv2.resize(image, size,
            interpolation=cv2.INTER_AREA if factor < 1 else cv2.INTER_LINEAR)
        _text(page, f"FRAME  {int(number)}", 694, 140, .6, LIDAR, right=True)
        delta = data.cameras[i, :3, 3] - data.cameras[0, :3, 3]
        for j, value in enumerate(np.rint(delta*1000).astype(int)):
            _text(page, f"{'XYZ'[j]}  {value:+d} mm", 46+221*j, 743, .72, weight=2)
        for window, projection in projections:
            _pose_overlay(page[window], projection, i, data.seq)
        _line(page, (525, 862), (ticks[i], 862), LIDAR, 3)
        for j, tick in enumerate(ticks):
            cv2.circle(page, (tick, 862), 7 if j == i else 3, WHITE if j <= i else DIM, -1, cv2.LINE_AA)
        _text(page, f"{stamps[i]-stamps[0]:.2f} / {duration:.2f} s", 1568, 869, .70, right=True)
        yield page


def _captions(font):
    # Use a locally supplied font. Neither fonts nor generated frames ship in a wheel.
    path = str(font.resolve(strict=True))
    if not re.fullmatch(r"[\w./ -]+", path):
        raise ValueError("unsupported font path")
    labels = [(346, 53, 28, "손목 카메라 탐색"), (345, 119, 20, "촬영 영상"),
              (260, 669, 19, "시작점 기준 이동량"), (1005, 118, 19, "최종 지도 · 위에서"),
              (1005, 474, 19, "최종 지도 · 옆에서"),
              (45, 767, 18, "초록색은 카메라 경로, 흰색은 현재 시야입니다")]
    return ",".join(f"drawtext=fontfile='{path}':text='{text}':x={x}:y={y}:"
                    f"fontsize={size}:fontcolor=0xABC6DC" for x, y, size, text in labels)


def animate(result: Path, inspection: Path, output: Path, *, korean_font=None):
    """Replay measured frames at half speed, without interpolating camera motion."""
    data = Inspection.load(result, inspection)
    label = _label(result, inspection)
    stamps, matrices = _arrays(inspection / "inspection.npz", "stamps", "intrinsics")
    if (stamps.shape != data.seq.shape or not 2 <= len(stamps) <= 300
            or stamps.dtype.kind not in "iuf" or not np.isfinite(stamps).all()):
        raise ValueError("expected a short sequence of camera timestamps")
    stamps = stamps.astype(float)
    steps = np.diff(stamps)
    if (not 1/48 <= steps[0] <= 1 or not np.allclose(steps, steps[0], atol=1e-6, rtol=0)
            or stamps[-1]-stamps[0] > 30):
        raise ValueError("animation requires a continuous, uniformly timed inspection up to 30 s")
    filters = (_captions(korean_font) + "," if korean_font else "") + "fps=24"
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    frames = _movie_frames(data, inspection / "photos", label, stamps, matrices)
    first = next(frames)
    command = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-n",
               "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", "1600x900",
               "-framerate", str(.5/steps[0]), "-i", "pipe:0", "-an", "-vf", filters,
               "-c:v", "libx264", "-threads", "2", "-preset", "fast", "-crf", "16",
               "-pix_fmt", "yuv420p", "-movflags", "+faststart"]
    # A later frame can still fail validation. Publish only a complete movie.
    with tempfile.TemporaryDirectory(dir=output.parent) as staging:
        pending = Path(staging).absolute() / "review.mp4"
        with subprocess.Popen([*command, str(pending)], stdin=subprocess.PIPE) as proc:
            proc.stdin.write(first)
            for frame in frames:
                proc.stdin.write(frame)
        if proc.returncode:
            raise RuntimeError(f"ffmpeg exited with code {proc.returncode}")
        os.link(pending, output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("result", "inspection", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--korean-font", type=Path, help="optional local Hangul font for MP4 captions")
    args = parser.parse_args()
    if args.output.suffix.lower() == ".mp4":
        animate(args.result, args.inspection, args.output, korean_font=args.korean_font)
    else:
        render(args.result, args.inspection, args.output)


if __name__ == "__main__":
    main()
