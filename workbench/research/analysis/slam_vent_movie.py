"""Cut the three Genesis passes into a silent 24 fps inspection demo.

The narrow wrist inset uses actual recorded pixels, rotated 180 degrees.
The side-by-side comparison uses two synchronized, upright virtual views.
"""
import argparse
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
import subprocess

import cv2
import numpy as np

from elesim_pilot.slam.recording import read_recording


_NAVY, _WHITE = (22, 16, 11), (247, 246, 238)
_FAINT, _GREEN, _BLUE, _AMBER = (203, 192, 177), (158, 237, 69), (242, 188, 97), (67, 180, 253)
_W, _H = 1280, 720


def _text(frame, text, x, y, size=.56, color=_WHITE, weight=1, align="left"):
    font = cv2.FONT_HERSHEY_DUPLEX
    if align == "right":
        x -= cv2.getTextSize(text, font, size, weight)[0][0]
    cv2.putText(frame, text, (x, y), font, size, color, weight, cv2.LINE_AA)


class Labels:
    def __init__(self, font):
        path = str(font.resolve(strict=True))
        if any(c in path for c in "';:,[]\\"):
            raise ValueError("use a simple local font path")
        self.font = path

    @lru_cache(maxsize=40)
    def mask(self, title, px):
        cmd = ["ffmpeg", "-nostdin", "-v", "error", "-f", "lavfi", "-i",
               "color=black:s=1400x128,format=gray", "-vf",
               f"drawtext=fontfile={self.font}:fontsize={px}:fontcolor=white:text='{title}':x=4:y=6",
               "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "gray", "pipe:1"]
        data = subprocess.check_output(cmd)
        a = np.frombuffer(data, np.uint8).reshape(128, 1400)
        # ffmpeg may use limited-range luma for a gray filter graph.
        a = cv2.normalize(a, None, 0, 255, cv2.NORM_MINMAX)
        x, y, w, h = cv2.boundingRect(a)
        if not w or not h or w+x == 1400:
            raise ValueError("label could not be typeset")
        return a[y:y+h, x:x+w, None].astype(np.float32)/255.

    def draw(self, frame, text, x, y, size, color=_WHITE, center=False):
        alpha = self.mask(text, size)
        h, w = alpha.shape[:2]
        if center:
            x -= w//2
        roi = frame[y:y+h, x:x+w]
        roi[:] = (1.-alpha)*roi + alpha*color


def _read(path):
    return json.loads(path.read_text())


def _frame(folder, row):
    file = folder/row["file"]
    if file.parent != folder or sha256(file.read_bytes()).hexdigest() != row["sha256"]:
        raise ValueError("image digest changed")
    return cv2.imread(str(file))


def _header(img, n, color):
    img[:47] = _NAVY
    img[18:31, 24:28] = color
    _text(img, f"0{n}   /   04", 42, 30, .51, color)
    _text(img, "GO2    +    ZED MINI", 160, 30, .49)
    _text(img, "GENESIS    /    SYNTHETIC REPLAY", 1256, 30, .46, _FAINT, align="right")


def _wide(photo, labels, n, title, subtitle):
    image = photo.copy()
    ramp = (np.linspace(0., 1., 185)**.68).reshape(-1, 1, 1)
    image[-185:] = (1.-ramp)*image[-185:] + ramp*_NAVY
    _header(image, n, (_AMBER, _BLUE, _GREEN)[n-1])
    labels.draw(image, title, 31, 589, 34)
    labels.draw(image, subtitle, 32, 648, 21, _FAINT)
    return image


def _slide(image, row, subtitle=False):
    x, y = (926, 658) if not subtitle else (475, 661)
    slide_mm = 1000*row["slide_m"]
    _text(image, "SLIDE", x, y, .48, _FAINT)
    _text(image, f"{slide_mm:03.0f} mm", x+320, y, .64, _GREEN, align="right")
    cv2.line(image, (x, y+18), (x+320, y+18), (92, 84, 71), 3)
    p = round(x+320*slide_mm/130)
    cv2.line(image, (x, y+18), (p, y+18), _GREEN, 3)
    cv2.circle(image, (p, y+18), 5, _GREEN, -1, cv2.LINE_AA)


def _pair(left, right, a, b, labels):
    if (a["file"] != b["file"] or not np.allclose(a["camera"], b["camera"])
            or a["pixels"] != b["pixels"]):
        raise ValueError("comparison must use the same virtual viewpoint")
    img = np.full((_H, _W, 3), _NAVY, np.uint8)
    _header(img, 4, _GREEN)
    for x, text, image, color, row in (
            (12, "Go2 라이다 단독", left, _BLUE, a),
            (646, "Go2 라이다 + 손목 ZED Mini", right, _GREEN, b)):
        img[70:90, x+12:x+16] = color
        labels.draw(img, text, x+29, 67, 24)
        img[111:576, x:x+620] = cv2.resize(image, (620, 465), interpolation=cv2.INTER_AREA)
        frac = row["hits"]/row["pixels"]
        _text(img, f"{100*frac:4.1f}%", x+606, 90, .68, color, align="right")
        img[576:580, x:x+round(620*frac)] = color
    labels.draw(img, "화면에서 복원된 표면이 보이는 비율   ·   검은 영역은 복원되지 않은 공간", 640, 597, 19,
                _FAINT, center=True)
    if a["slide_m"] is None:
        labels.draw(img, "입구로 접근하는 가상 시점", 640, 651, 22, center=True)
    else:
        _slide(img, a, True)
        labels.draw(img, "같은 손목 경로", 32, 653, 19)
        labels.draw(img, "추가 면은 표시 전용", 1060, 653, 19, _GREEN)
    return img


def _dots(image, row):
    pts = np.asarray(row["projected_points"])
    if len(pts) < 8:
        raise ValueError("expected visible measured returns on the wall")
    for x, y in pts:
        cv2.circle(image, (int(x), int(y)), 2, (253, 219, 121), -1, cv2.LINE_AA)


def _shots(root, info, frames, labels):
    def rows(scene, shot):
        return [r for r in info["scenes"][scene]["records"] if r["shot"] == shot]

    ref, laser = rows("reference", "wide"), rows("laser", "wide")
    for a, b in zip(ref, laser, strict=True):
        if not np.allclose(a["camera"], b["camera"]):
            raise ValueError("wide views must match")
        yield "reference", _wide(_frame(root/"reference", a), labels, 1, "벽 너머의 직선 벤트",
                                 "합성 원본   /   입구 34 × 24 cm     관 길이 1.30 m")
    for row in laser:
        image = _frame(root/"laser", row)
        _dots(image, row)
        yield "laser", _wide(image, labels, 2, "Go2가 본 벽과 입구",
                             "파란 점은 라이다 관측점입니다.  검은 빈 곳은 복원되지 않은 영역입니다.")
    t = np.asarray(info["times"])
    for row in rows("reference", "arm"):
        image = _wide(_frame(root/"reference", row), labels, 3, "팔을 곧게 펴고 13 cm 전진",
                      "기록된 관절 경로를 재생했습니다.")
        # The synthetic sensor renders upside down. Both the inset and the
        # final two virtual views are displayed upright.
        k = min(len(frames)-1, int(np.searchsorted(t, row["i"]/info["fps"], "right"))-1)
        img = cv2.resize(cv2.rotate(frames[k], cv2.ROTATE_180), (260, 195), interpolation=cv2.INTER_AREA)
        image[66:301, 22:286] = _NAVY
        image[68:263, 24:284] = img
        _text(image, "ZED MINI   /   RGB", 36, 288, .44, _GREEN)
        _text(image, f"{k+1:02d} / 21", 274, 288, .4, _FAINT, align="right")
        _slide(image, row)
        yield "arm", image
    for mode in ("approach", "optical"):
        for a, b in zip(rows("laser", mode), rows("fusion", mode), strict=True):
            image = _pair(_frame(root/"laser", a), _frame(root/"fusion", b), a, b, labels)
            yield mode, image
    for _ in range(2*info["fps"]):
        yield "hold", image


def run(root, sensors, output, font):
    info = _read(root/"render.json")
    meta, frames = read_recording(sensors)
    rgb = [f.bgr for f in frames]
    if (len(rgb) != 21 or not all(a.shape == (240, 320, 3) for a in rgb)
            or meta["sha256"] != info["source"]["original"] or info["fps"] != 24):
        raise ValueError("expected matching vent recording")
    cv2.setNumThreads(1)
    labels = Labels(font)
    output.mkdir(parents=True, exist_ok=False)
    movie = output/"Go2-ZED-vent.mp4"
    cmd = ["ffmpeg", "-v", "error", "-n", "-f", "rawvideo", "-pix_fmt", "bgr24",
           "-s", "1280x720", "-r", "24", "-i", "-", "-an", "-c:v", "libx264",
           "-preset", "medium", "-crf", "16", "-threads", "4", "-pix_fmt", "yuv420p",
           "-movflags", "+faststart", str(movie)]
    counts = {}
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as encoder:
        for name, frame in _shots(root, info, rgb, labels):
            if frame.shape != (_H, _W, 3) or frame.dtype != np.uint8:
                raise ValueError("unexpected Genesis frame")
            frame = frame.copy()
            count = counts.get(name, 0)
            counts[name] = count+1
            if count == 0 or (name == "arm" and count == 72):
                file = output/f"{name}-{count}.jpg"
                if not cv2.imwrite(str(file), frame, [cv2.IMWRITE_JPEG_QUALITY, 96]):
                    raise OSError("failed to write poster")
            encoder.stdin.write(frame.tobytes())
        encoder.stdin.close()
        if encoder.wait():
            raise RuntimeError("encoder failed")
    report = dict(sha256=sha256(movie.read_bytes()).hexdigest(), source=info["source"],
                  preview=info["preview"], counts=counts, fps=24, seconds=sum(counts.values())/24,
                  render_sha256=sha256((root/"render.json").read_bytes()).hexdigest(),
                  inset="21 original synthetic RGB captures, upright roll, previous sample held",
                  views="Genesis offline camera replay, measured slide interpolated, final 2 s held")
    (output/"movie.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
    print(report["counts"], report["seconds"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("sensors", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--font", type=Path, required=True, help="local Korean TrueType font")
    run(**vars(parser.parse_args()))
