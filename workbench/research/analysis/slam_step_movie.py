"""Compose a 1x, silent Genesis trial replay from captured WebRTC views and UI draws.

Usage: python3 -m workbench.research.analysis.slam_step_movie --trial RUN
--poses SCORES --output trial.mp4. The optional path is the final map at
each scan publication time. All video tracks hold the latest recorded image.
"""
from __future__ import annotations

import argparse
import bisect
import csv
import json
import math
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import cv2
import numpy as np


_W, _H = 1280, 720
_INK, _PAPER, _BORDER = (23, 17, 12), (38, 30, 23), (65, 53, 40)
_WHITE, _GREY = (246, 244, 238), (198, 179, 159)
_AQUA, _GOLD, _RED = (198, 222, 60), (105, 199, 252), (102, 107, 255)
_OBSERVER = (16, 56, 816, 459)
_EYE = (16, 546, 280, 158)
_PANEL = (848, 56, 416, 601)


def _text(image, text, x, y, scale=.47, color=_WHITE, *, right=False, weight=1):
    font = cv2.FONT_HERSHEY_SIMPLEX
    if right:
        x -= cv2.getTextSize(text, font, scale, weight)[0][0]
    cv2.putText(image, text, (x, y), font, scale, color, weight, cv2.LINE_AA)


def _read(path):
    return json.loads(path.read_text())


def _clock(rows):
    times = np.asarray([r["t"] for r in rows], float)
    if not len(times) or not np.isfinite(times).all() or np.any(np.diff(times) < 0.):
        raise ValueError("missing or unordered capture times")
    return times


class _Track:
    def __init__(self, root, rows, window, box):
        self.root = root.resolve()
        self.box = box
        self.rows = [r for r in rows if window[0] <= r["t"] < window[1]]
        self.times = _clock(self.rows)
        self.index = -1
        self.used = set()
        self.image = None

    def draw(self, canvas, t):
        x, y, w, h = self.box
        canvas[y:y+h, x:x+w] = _PAPER
        index = bisect.bisect_right(self.times, t)-1
        if index < 0:
            _text(canvas, "Waiting for first frame", x+w//2-88, y+h//2, .46, _GREY)
            return None
        row = self.rows[index]
        if index != self.index:
            path = (self.root/row["file"]).resolve()
            if self.root not in path.parents or not path.is_file():
                raise ValueError(f"missing or invalid recorded image {path.name}")
            image = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError(f"cannot decode {path.name}")
            ih, iw = image.shape[:2]
            scale = min(w/iw, h/ih)
            size = (max(1, round(iw*scale)), max(1, round(ih*scale)))
            self.image = cv2.resize(image, size, interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
            self.index = index
            self.used.add(index)
        ih, iw = self.image.shape[:2]
        x, y = x+(w-iw)//2, y+(h-ih)//2
        canvas[y:y+ih, x:x+iw] = self.image
        return row


class _Path:
    """Join offline mapped nodes to actual publication times, never wall vs monotonic."""

    def __init__(self, trial, poses, window, identity):
        score = _read(poses/"report.json")
        if (score["source"], score["boot"]) != identity:
            raise ValueError("poses from a different trial")
        times = {p["seq"]: p["t"] for p in _read(trial/"publications.json") if p["ok"]}
        with (poses/"nodes.csv").open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        for r in rows:
            r["t"] = times[int(r["seq"])]
        rows = [r for r in rows if window[0] <= r["t"] < window[1]]
        self.times = _clock(rows)
        self.seq = np.array([int(r["seq"]) for r in rows])
        xy = np.array([[[r[f"body_{key}_x"], r[f"body_{key}_y"]] for r in rows]
                       for key in ("truth", "estimated")], float)
        if not np.isfinite(xy).all() or np.any(np.diff(self.seq) <= 0):
            raise ValueError("invalid XY trajectory")
        low, high = xy.min(axis=(0, 1)), xy.max(axis=(0, 1))
        self.scale = min(168./max(.1, high[0]-low[0]), 102./max(.1, high[1]-low[1]))
        xy = (xy-.5*(low+high))*[self.scale, -self.scale]
        self.xy = np.rint(xy + [734, 608]).astype(np.int32)

    def draw(self, canvas, t):
        _text(canvas, "XY  /  FINAL MAP", 637, 537, .44, _GREY)
        canvas[546:704, 636:832] = _PAPER
        n = bisect.bisect_right(self.times, t)
        for i, (points, color, label) in enumerate(zip(self.xy, (_GOLD, _AQUA), ("Sim", "SLAM"))):
            x = 648+i*85
            cv2.line(canvas, (x, 684), (x+18, 684), color, 2, cv2.LINE_AA)
            _text(canvas, label, x+24, 689, .42, _WHITE)
            if not n:
                continue
            # Do not draw a straight edge through an untracked scan gap.
            for group in np.split(points[:n], np.flatnonzero(np.diff(self.seq[:n]) != 1)+1):
                if len(group) == 1:
                    cv2.circle(canvas, tuple(group[0]), 1, color, -1, cv2.LINE_AA)
                else:
                    cv2.polylines(canvas, [group], False, color, 3 if not i else 1, cv2.LINE_AA)
            cv2.circle(canvas, tuple(points[n-1]), 5 if not i else 3, color, -1, cv2.LINE_AA)


class Trial:
    def __init__(self, trial, poses=None):
        steps = _read(trial/"steps.json")
        self.start, self.end = (float(r["t"]) for r in steps["stamps"]["on"])
        self.duration = self.end-self.start
        if not math.isfinite(self.duration) or self.duration <= 0.:
            raise ValueError("invalid mapping window")
        rows = [r for r in steps["rows"] if r["phase"] == "on" and self.start <= r["t"] < self.end]
        self.work = np.array([r["work"] for r in rows], float)
        if not np.isfinite(self.work).all() or np.any(self.work < 0.):
            raise ValueError("invalid work time")
        # The step row timestamp marks the start, not when work was known.
        self.times = _clock(rows)+(self.work+np.array([r.get("pacing", 0.) for r in rows]))/1000.
        if not np.isfinite(self.times).all() or np.any(np.diff(self.times) < 0.):
            raise ValueError("invalid step completion times")
        self.front = (trial/"summary.json").is_file() and "front_fov_y_deg" in _read(trial/"summary.json").get("fixture", {})
        media = _read(trial/"media.json")
        panel = _read(trial/"panel/report.json")
        self.identity = (media["source"], media["boot"])
        if (panel["source"], panel["boot"]) != self.identity:
            raise ValueError("panel from a different source or boot")
        window = (self.start, self.end)
        self.tracks = {
            "observer": _Track(trial, media["captures"]["observer"], window, _OBSERVER),
            "hand_eye_preview": _Track(trial, media["captures"]["hand_eye_preview"], window, _EYE),
            "panel": _Track(trial/"panel", panel["draws"], window, _PANEL),
        }
        self.path = _Path(trial, poses, window, self.identity) if poses else None
        self.p99 = float(np.percentile(self.work, 99))
        self.over = int((self.work > 10.).sum())
        self.limit = max(12., math.ceil(self.work.max()/2.)*2.)

    def _chart(self, canvas, t):
        end = 620 if self.path else 832
        _text(canvas, "SIM STEP WORK", 312, 537, .44, _GREY)
        _text(canvas, "excl. pacing", end, 537, .42, _GREY, right=True)
        canvas[546:704, 312:end] = _PAPER
        x0, x1, y0, y1 = 324, end-64, 561, 634
        horizon = min(3., self.duration)
        selected = (self.times <= t) & (self.times >= t-horizon)
        work = self.work[selected]
        x = x1 + (x1-x0)*(self.times[selected]-t)/horizon
        y = y1 - work*(y1-y0)/self.limit
        line = round(y1-10.*(y1-y0)/self.limit)
        cv2.line(canvas, (x0, y1), (x1, y1), _BORDER)
        cv2.line(canvas, (x0, line), (x1, line), _GOLD)
        _text(canvas, "10 ms", x1+7, line+5, .41, _GOLD)
        if len(work):
            pts = np.rint(np.column_stack((x, y))).astype(np.int32)
            cv2.polylines(canvas, [pts], False, _AQUA, 1, cv2.LINE_AA)
            for p in pts[work > 10.]:
                cv2.circle(canvas, tuple(p), 2, _RED, -1, cv2.LINE_AA)
            cv2.circle(canvas, tuple(pts[-1]), 3, _RED if work[-1] > 10. else _AQUA, -1, cv2.LINE_AA)
        _text(canvas, "Window p99", x0, 663, .46, _GREY)
        _text(canvas, f"{self.p99:.2f} ms", end-13, 663, .50, _WHITE, right=True)
        _text(canvas, "Over 10 ms", x0, 688, .46, _GREY)
        _text(canvas, f"{self.over:,} / {len(self.work):,} steps", end-13, 688, .46,
              _RED if self.over else _AQUA, right=True)

    def frame(self, elapsed):
        if not 0. <= elapsed < self.duration:
            raise ValueError("frame outside mapping window")
        t = self.start+elapsed
        canvas = np.full((_H, _W, 3), _INK, np.uint8)
        shown = {key: track.draw(canvas, t) for key, track in self.tracks.items()}
        canvas[17:39, 16:20] = _AQUA
        _text(canvas, "GENESIS", 31, 36, .69, _WHITE, weight=2)
        _text(canvas, "Go2 + ZED Mini", 155, 36, .59, _WHITE)
        _text(canvas, "GO2 FRONT" if self.front else "OBSERVER", 390, 35, .47, _GREY)
        _text(canvas, f"1x    {elapsed:05.2f} / {self.duration:05.2f} s", 832, 36, .52, _AQUA, right=True)
        _text(canvas, "WRIST CAMERA", 16, 537, .44, _GREY)
        _text(canvas, "PILOT SLAM", 848, 36, .60, _WHITE, weight=2)
        for name, x, y in (("observer", 598, 35), ("hand_eye_preview", 296, 537)):
            row = shown[name]
            if row and t-row["t"] >= .30:
                _text(canvas, f"Held {t-row['t']:.1f}s", x, y, .4, _GOLD, right=True)
        panel = shown["panel"]
        if panel:
            phase = "STALE" if panel["stale"] else panel["phase"].upper()
            _text(canvas, f"{panel['frames']:,} scans", 1134, 35, .45, _GREY, right=True)
            _text(canvas, phase, 1264, 36, .49, _AQUA if phase == "TRACKING" else _GOLD, right=True)
        self._chart(canvas, t)
        if self.path:
            self.path.draw(canvas, t)
        _text(canvas, "WebRTC receive time  /  latest frame held", 848, 680, .44, _GREY)
        _text(canvas, "SLAM panel rendered from Pilot samples", 848, 702, .44, _GREY)
        return canvas


def render(trial, output, *, poses=None, fps=30):
    if not 1 <= fps <= 120:
        raise ValueError("expected 1..120 video frames per second")
    preview, meta = output.with_suffix(".jpg"), output.with_suffix(".json")
    if output.suffix.lower() != ".mp4" or any(p.exists() for p in (preview, meta, output)):
        raise ValueError("expected a new .mp4 output with free preview and metadata paths")
    scene = Trial(trial, poses)
    count = math.ceil(scene.duration*fps)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        movie = Path(tmp)/"clip.mp4"
        command = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-f", "rawvideo",
                   "-pix_fmt", "bgr24", "-s:v", f"{_W}x{_H}", "-r", str(fps), "-i", "pipe:0",
                   "-an", "-c:v", "libx264", "-threads", "4", "-crf", "17", "-pix_fmt", "yuv420p",
                   "-movflags", "+faststart", str(movie)]
        with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
            for i in range(count):
                image = scene.frame(i/fps)
                if i == count*2//3:
                    still = image
                encoder.stdin.write(image.tobytes())
            encoder.stdin.close()
            if encoder.wait() != 0:
                raise RuntimeError("ffmpeg failed to encode the trial movie")
        if not all(track.used for track in scene.tracks.values()):
            raise ValueError("an entire stream fell outside the video sample times")
        if not cv2.imwrite(str(preview), still):
            raise RuntimeError("could not save trial preview")
        movie.rename(output)
    result = dict(source=scene.identity[0], boot=scene.identity[1], window="on", fps=fps, frames=count,
                  start=scene.start, end=scene.end, playback_duration_s=count/fps, xy=bool(scene.path),
                  p99_work_ms=scene.p99, over_10ms=scene.over, steps=len(scene.work),
                  tracks={key: dict(in_window=len(track.rows), shown=len(track.used))
                          for key, track in scene.tracks.items()})
    meta.write_text(json.dumps(result, allow_nan=False, indent=2)+"\n")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trial", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--poses", type=Path)
    parser.add_argument("--fps", type=int, default=30)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    print(json.dumps(render(args.trial, args.output, poses=args.poses, fps=args.fps)))


if __name__ == "__main__":
    main()
