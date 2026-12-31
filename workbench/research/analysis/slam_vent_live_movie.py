"""Film the measured straight insertion and matched Genesis reconstructions.

The four chapters show the synthetic fixture, its laser reconstruction,
received video during the physical simulation and two fixed-view replays.
All overlays except motion and work bars refer to the completed trial.
"""
from __future__ import annotations

import argparse
from bisect import bisect_right
import csv
from hashlib import sha256
import json
import math
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from .slam_step_movie import Trial
from .slam_vent_movie import Labels, _text


_W, _H, _FPS = 1280, 720, 30
_INK = (28, 21, 15)
_WHITE, _SILVER = (250, 248, 244), (204, 191, 170)
_GREEN, _BLUE, _ORANGE = (172, 229, 56), (255, 191, 86), (83, 184, 250)
_EDGES = (82, 65, 49)


def _read(path):
    return json.loads(path.read_bytes())


def _verify(info, motion, visibility):
    pair, scenes = info["comparison"], info["scenes"]
    aperture = motion["aperture_m"]
    if (not info["static_physics_build"] or info["resolution"] != [_W, _H]
            or scenes["reference"]["revision"] != motion["scene_revision"]
            or motion["digest"] != pair["original"] or motion["digest"] != visibility["sensor_digest"]
            or not visibility["raised"] or visibility["tolerance_m"] != .05
            or any(visibility["aperture_m"][k] != v for k, v in aperture.items())
            or pair["inspection"]["collision"] or pair["blind"]["collision_sha256"] !=
            pair["full"]["collision_sha256"]
            or bool(pair["blind"]["observed_faces"]) != bool(pair.get("body_photo"))
            or motion["contact_steps"] or not motion["entered_pairs"]):
        raise ValueError("inconsistent fixture, contact, sensor or collision data")
    for key in ("full", "blind"):
        if not scenes[key]["revision"] == visibility["revisions"][key] == pair[key]["revision"]:
            raise ValueError("different replay revision")
        for view in ("front", "entrance", "inside"):
            matrix = scenes[key]["views"][view]["world_from_gl_camera"]
            if matrix != scenes["reference"]["views"][view]["world_from_gl_camera"]:
                raise ValueError("different Genesis viewpoints")


def _path(scenes):
    route = scenes["reference"].get("dolly", [])
    for key in ("blind", "full"):
        other = scenes[key].get("dolly", [])
        if len(other) != len(route) or any(a["world_from_gl_camera"] != b["world_from_gl_camera"]
                                            for a, b in zip(route, other)):
            raise ValueError("different comparison paths")
    if route and len(route) != 4*_FPS:
        raise ValueError("render with --dolly 120 for a four-second camera pass")
    return range(len(route))


def _image(root, row):
    path = (root/row["file"]).resolve()
    if root.resolve() not in path.parents or sha256(path.read_bytes()).hexdigest() != row["sha256"]:
        raise ValueError("missing or mismatched Genesis capture")
    image = cv2.imread(str(path))
    if image is None or image.shape != (_H, _W, 3):
        raise ValueError("unexpected capture dimensions")
    return image


def _page(section, title, labels):
    frame = np.full((_H, _W, 3), _INK, np.uint8)
    _text(frame, "EleSim     /     Go2    +    ZED Mini", 32, 36, .56, _SILVER)
    _text(frame, "GENESIS     /     SIMULATION", 1248, 36, .51, _SILVER, align="right")
    for i in range(4):
        x = 31+305*i
        frame[53:56, x:x+299] = _GREEN if i == section-1 else _EDGES
    _text(frame, f"0{section}", 31, 110, 1.10, _GREEN, weight=2)
    labels.draw(frame, title, 102, 78, 33, _WHITE)
    return frame


def _fit(image, dst, x, y, w, h):
    dst[y:y+h, x:x+w] = cv2.resize(image, (w, h), interpolation=cv2.INTER_AREA)


class Film:
    def __init__(self, trial, motion, render, visibility, font):
        self.labels = Labels(font)
        self.live = Trial(trial)
        self.m = _read(motion/"report.json")
        self.info, self.score = _read(render/"render.json"), _read(visibility/"report.json")
        _verify(self.info, self.m, self.score)
        if self.live.identity != (self.m["source"], self.m["boot"]):
            raise ValueError("wrong motion recording")
        with (motion/"motion.csv").open(newline="") as stream:
            self.rows = list(csv.DictReader(stream))
        self.clock = [float(r["t"]) for r in self.rows]
        if (not self.live.start <= self.clock[0] < self.clock[-1] < self.live.end
                or len(self.rows) != self.m["samples"] or np.any(np.diff(self.clock) <= 0.)):
            raise ValueError("wrong motion timestamps")
        # Hold only already-received frames, including the entry hold before motion.
        from .slam_step_movie import _Track

        captures = _read(trial/"media.json")["captures"]
        window = self.live.start-.5, self.live.end
        self.observer = _Track(trial, captures["observer"], window, (32, 178, 736, 414))
        self.eye = _Track(trial, captures["hand_eye_preview"], window, (788, 178, 460, 259))
        self.front = bool(self.info["comparison"].get("body_photo"))
        self.path = _path(self.info["scenes"])
        self.root = render
        self.photos = {name: {view: _image(render, r) for view, r in scene["views"].items()}
                       for name, scene in self.info["scenes"].items()}

    def view(self, key, index):
        if isinstance(index, str):
            return self.photos[key][index]
        return _image(self.root, self.info["scenes"][key]["dolly"][index])

    def opening(self, view):
        img = _page(1, "벽 안쪽으로 이어지는 직선 환기구", self.labels)
        main = self.view("reference", view)
        _fit(main, img, 32, 150, 928, 522)
        for y, title, measurement in ((183, "입구 너비와 높이", "34 x 30 cm"),
                                      (327, "관 길이", "1.30 m"), (471, "팔 전진 거리", f"{self.m['travel_m']*1000:.0f} mm")):
            self.labels.draw(img, title, 989, y, 21, _SILVER)
            _text(img, measurement, 989, y+73, 1.02, _WHITE, 2)
            img[y+99:y+101, 989:1248] = _EDGES
        self.labels.draw(img, "가상 원본 장면", 989, 639, 22, _GREEN)
        return img

    def compare(self, view, *, original=False):
        page = 2 if original else 4
        title = "Go2 라이다가 복원한 공간" if original else "손목 카메라가 더한 표면"
        img = _page(page, title, self.labels)
        if self.path:
            self.labels.draw(img, "최종 지도   ·   가상 관찰 시점", 940, 88, 21, _SILVER)
        a, b = ("reference", "blind") if original else ("blind", "full")
        labels = dict(reference="가상 원본", blind="Go2 라이다", full="Go2 라이다 + ZED Mini")
        if self.front:
            labels.update(blind="Go2 라이다 + 전방 RGB", full="Go2 라이다 + 전방 RGB + ZED Mini")
        colors = dict(reference=_ORANGE, blind=_BLUE, full=_GREEN)
        for x, name in ((32, a), (648, b)):
            color = colors[name]
            self.labels.draw(img, labels[name], x, 156, 24, color)
            _fit(self.view(name, view), img, x, 196, 600, 338)
            img[535:538, x:x+600] = color
        if original:
            self.labels.draw(img, "지도에서 짙은 배경으로 보이는 곳은 복원된 표면이 없습니다.",
                             32, 579, 25, _WHITE)
            self.labels.draw(img, "같은 위치에서 본 두 장면   ·   본체 고정   ·   손목 영상과 깊이 제외",
                             32, 641, 20, _SILVER)
        else:
            cover = self.score["coverage"]["hidden"]
            for x, key in ((32, "blind"), (648, "full")):
                self.labels.draw(img, "가려진 내벽의 복원 비율", x, 571, 22, _SILVER)
                value = 100*cover[key]["fraction"]
                _text(img, f"{value:.1f}%", x+598, 594, .86, colors[key], 2, "right")
                img[608:614, x:x+600] = _EDGES
                img[608:614, x:x+round(6*value)] = colors[key]
            self.labels.draw(img, "입구에 가린 내벽 중 복원면이 5 cm 안에 있는 비율   ·   손목 보강면은 표시 전용",
                             32, 655, 21, _WHITE)
        return img

    def insertion(self, elapsed):
        img = _page(3, "본체는 고정하고 팔만 전진", self.labels)
        t = self.live.start+elapsed
        for track in (self.observer, self.eye):
            if track.draw(img, t) is None:
                raise ValueError("missing opening image")
        # The virtual wrist is mounted upside down. This is display-only.
        x0, y0, width, height = self.eye.box
        wrist = img[y0:y0+height, x0:x0+width]
        wrist[:] = cv2.rotate(wrist, cv2.ROTATE_180)
        self.labels.draw(img, "Go2 전방 카메라" if self.front else "외부 카메라", 32, 140, 20, _SILVER)
        self.labels.draw(img, "손목 카메라   ·   180° 회전", 788, 140, 20, _SILVER)
        _text(img, f"1x    /    {elapsed:.2f} s", 1248, 109, .72, _GREEN, 1, "right")
        self.labels.draw(img, "입구 기준 렌즈 위치", 788, 480, 21, _WHITE)
        sample = bisect_right(self.clock, t)-1
        x0, x1 = 792, 1240
        start = float(self.rows[0]["insertion_m"])
        end = float(self.rows[-1]["insertion_m"])
        y = 555
        mouth = round(x0-start/(end-start)*(x1-x0))
        img[y-4:y+4, x0:x1] = _EDGES
        img[y-24:y+24, mouth-1:mouth+1] = _ORANGE
        _text(img, "0", mouth-6, y+51, .5, _ORANGE)
        if sample >= 0:
            x = float(self.rows[sample]["insertion_m"])
            marker = round(x0+np.clip((x-start)/(end-start), 0., 1.)*(x1-x0))
            hue = _BLUE if x < 0. else _GREEN
            img[y-4:y+4, x0:marker] = hue
            cv2.circle(img, (marker, y), 9, hue, -1, cv2.LINE_AA)
            _text(img, f"{1000*x:+.0f} mm", 1248, 503, .90, hue, 2, "right")
        self.labels.draw(img, "실시간 시뮬레이션   ·   수신된 두 영상과 라이다 발행 시점의 손목 위치",
                         32, 644, 20, _SILVER)
        _text(img, f"STEP    P99    {self.live.p99:.2f} ms", 1248, 665, .60, _WHITE, 1, "right")
        return img

    def frames(self):
        if self.path:
            yield from _hold(self.opening("front"), 1.)
            for i in self.path:
                yield self.opening(i)
            yield from _hold(self.compare("front", original=True), 1.)
            for i in self.path:
                yield self.compare(i, original=True)
        else:
            for key, length in (("front", 2.5), ("inside", 2.5)):
                yield from _hold(self.opening(key), length)
            yield from _hold(self.compare("front", original=True), 3.)
        count = math.ceil(self.live.duration*_FPS)
        for i in range(count):
            yield self.insertion(i/_FPS)
        if self.path:
            for i in self.path:
                yield self.compare(i)
            yield from _hold(self.compare("inside"), 3.)
        else:
            for view, length in (("entrance", 3.), ("inside", 5.)):
                yield from _hold(self.compare(view), length)


def _hold(frame, seconds):
    for _ in range(round(seconds*_FPS)):
        yield frame


def encode(film, output):
    output.mkdir(parents=True, exist_ok=False)
    frames = 0
    with TemporaryDirectory(dir=output) as tmp:
        clip = Path(tmp)/"Go2-ZED.mp4"
        command = ["ffmpeg", "-v", "error", "-nostdin", "-f", "rawvideo", "-pix_fmt", "bgr24",
                   "-s:v", f"{_W}x{_H}", "-r", str(_FPS), "-i", "pipe:0", "-an", "-c:v", "libx264",
                   "-threads", "4", "-crf", "16", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(clip)]
        with subprocess.Popen(command, stdin=subprocess.PIPE) as proc:
            for frame in film.frames():
                if frames in {0, 3*_FPS, 6*_FPS, 12*_FPS, 15*_FPS, 20*_FPS}:
                    if not cv2.imwrite(str(output/f"at-{frames//_FPS:02d}.png"), frame):
                        raise RuntimeError("preview write failed")
                proc.stdin.write(memoryview(frame))
                frames += 1
                if proc.poll() is not None:
                    raise RuntimeError("encoder exited early")
            proc.stdin.close()
            if proc.wait():
                raise RuntimeError("video encoding failed")
        clip.rename(output/clip.name)
    info = dict(fps=_FPS, dolly=len(film.path), frames=frames, duration_s=frames/_FPS, motion=film.m,
                displayed=dict(observer=len(film.observer.used), wrist=len(film.eye.used)),
                timebase="WebRTC receive and LiDAR publication times, latest available, 1x",
                p99_step_work_ms=film.live.p99, over_10ms=film.live.over, steps=len(film.live.work),
                sensors=film.info["comparison"]["original"], environment=film.score["revisions"])
    (output/"movie.json").write_text(json.dumps(info, allow_nan=False, indent=2)+"\n")
    print(frames, "frames", info["displayed"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("trial", "motion", "render", "visibility", "font", "output"):
        parser.add_argument("--"+key, type=Path, required=True)
    args = vars(parser.parse_args())
    output = args.pop("output")
    cv2.setNumThreads(1)
    encode(Film(**args), output)


if __name__ == "__main__":
    main()
