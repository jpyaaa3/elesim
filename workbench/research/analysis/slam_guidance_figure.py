"""Render the Korean inspection-depth comparison from saved arrays and scores.

python3 -m workbench.research.analysis.slam_guidance_figure ROOT OUTPUT.png --font FONT.ttf
Uses local FFmpeg drawtext and a supplied Korean font.
"""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import zipfile

import cv2
import numpy as np

from .slam_guidance_score import score
from .slam_quality_figure import DIM, ERROR, MINT, PANEL, WHITE, Figure


SEED = (255, 223, 79)
NO_DEPTH = (7, 12, 20)
HATCH = (43, 54, 65)
STRIPE = np.s_[:, 155:165]
DETAIL = np.s_[100:140, 112:208]


def _case(root, name, report):
    item = report["cases"][name]
    source = root / f"{name}.npz"
    if source.is_symlink() or source.stat().st_size > 8 << 20:
        raise ValueError("invalid experiment file")
    with zipfile.ZipFile(source) as archive:
        if sum(member.file_size for member in archive.infolist()) > 8 << 20:
            raise ValueError("oversized guidance experiment")
    with np.load(source, allow_pickle=False) as archive:
        arrays = {k: archive[k] for k in ("bgr", "sparse", "wide", "guided", "truth")}
    bgr, sparse = arrays["bgr"], arrays["sparse"]
    if (bgr.shape != (240, 320, 3) or bgr.dtype != np.uint8 or sparse.shape != bgr.shape[:2]
            or np.count_nonzero(sparse) != item["seeds"]
            or sha256(bgr.tobytes()+sparse.tobytes()).hexdigest() != item["input_sha256"]):
        raise ValueError("input identity mismatch")
    for key in ("wide", "guided"):
        trial = item["trials"][key]
        proposals = arrays[key]
        if (proposals.shape != sparse.shape or not np.isfinite(proposals).all()
                or (proposals < 0).any() or np.any((proposals > 0) & (sparse > 0))
                or trial["span_px"] != 36 or trial["use_rgb"] != (key == "guided")):
            raise ValueError("invalid or overlapping proposal layer")
        # Follow the scorer's convention only for the consistency check.
        # The rendered estimate never includes the measured depth layer.
        metric = score(arrays["truth"], sparse, sparse+proposals, near=.12, far=4.)["filled"]
        if any(metric[k] != trial["filled"][k] for k in ("pixels", "predictions", "correct_2cm", "usable")):
            raise ValueError("saved scores disagree with depth arrays")
    return arrays


def _palette(z):
    # One shared metric optical-Z scale, including the evaluation reference.
    return np.stack([np.interp(z, [.5, 1., 1.5], channel)
                     for channel in [(45, 63, 221), (210, 143, 108), (193, 237, 197)]], axis=-1).astype(np.uint8)


def _tile(fig, data, key, x, y, *, detail=False):
    crop = DETAIL if detail else np.s_[:, :]
    size = (288, 120) if detail else (576, 432)
    values = data[key][crop]
    if key == "bgr":
        image = cv2.cvtColor(values, cv2.COLOR_BGR2RGB)
    else:
        if values.max() > 1.50001 or np.any((values > 0) & (values < .49999)):
            raise ValueError("comparison needs a wider depth legend")
        image = _palette(values)
        unknown = values == 0
        image[unknown] = NO_DEPTH
        hatch = np.indices(values.shape).sum(0) % (4 if detail else 7) == 0
        image[unknown & hatch] = HATCH
    out = cv2.resize(image, size, interpolation=cv2.INTER_NEAREST)
    if key != "truth":
        v, u = np.nonzero(data["sparse"][crop])
        xx = np.floor((u+.5)*size[0]/values.shape[1]).astype(int)
        yy = np.floor((v+.5)*size[1]/values.shape[0]).astype(int)
        for center in zip(xx, yy):
            if key == "bgr":
                cv2.circle(out, center, 4, NO_DEPTH, -1, cv2.LINE_AA)
            cv2.circle(out, center, 3 if key == "bgr" or detail else 2, SEED, -1, cv2.LINE_AA)
    fig.rgb[y:y+size[1], x:x+size[0]] = out


def _legend(fig):
    fig.text(40, 47, "색 경계가 깊이 추정에 미치는 영향", 43)
    fig.text(41, 98, "합성 실험   /   320 × 240 화소   /   추정값은 측정 지도와 분리하며 SLAM과 충돌 판정에 쓰지 않습니다.", 22, DIM)
    cv2.circle(fig.rgb, (966, 47), 8, SEED, -1, cv2.LINE_AA)
    fig.text(990, 48, "깊이 표본", 22)
    fig.rect(1150, 34, 38, 26, "070C14")
    for d in range(0, 24, 6):
        cv2.line(fig.rgb, (1150+d, 59), (1164+d, 34), HATCH, 2)
    fig.text(1202, 48, "미측정 · 추정 없음", 22)
    fig.text(1437, 47, "광축 깊이", 21)
    fig.rgb[36:56, 1555:1865] = _palette(np.linspace(.5, 1.5, 310))
    for xx, label in ((1555, "0.5 m"), (1710, "1.0 m"), (1865, "1.5 m")):
        fig.text(xx, 81, label, 19, DIM, "center")


def _entrance(fig, data, item):
    fig.text(40, 161, "A    배관 입구에서 같은 라이다 표본으로 추정한 깊이", 30, MINT)
    fig.text(1876, 162, "두 방법 모두 삼각형의 최대 변 길이 36 px", 21, DIM, "right")
    for x, key, title in ((36, "bgr", "카메라 영상과 라이다 표본"),
                          (660, "wide", "색을 쓰지 않은 깊이 추정"),
                          (1284, "guided", "색 경계를 이용한 깊이 추정")):
        fig.rect(x, 194, 600, 588, PANEL)
        fig.text(x+19, 226, title, 25)
        _tile(fig, data, key, x+12, 256)
        if key == "bgr":
            count = item["seeds"]
            fig.text(x+20, 718, f"입력 표본   {count:,}개   /   전체 화소의 {count/data['sparse'].size:.2%}", 22)
            fig.text(x+20, 756, f"깊이 표본이 없는 화소   {data['sparse'].size-count:,}개", 21, DIM)
            continue
        measured = item["trials"][key]["filled"]
        total = measured["predictions"]
        bad = total - measured["correct_2cm"]
        rate = measured["usable"]/measured["pixels"]
        fig.text(x+20, 718, f"새 추정   {total:,}개   /   빈 화소의 {rate:.2%}", 22)
        fig.text(x+20, 756, f"오차 2 cm 초과   {bad:,}개   /   추정의 {bad/total:.2%}", 21, ERROR)


def _controls(fig, cases):
    slot, paint, plain = cases
    if (not all(np.array_equal(slot[k], paint[k]) for k in ("bgr", "sparse", "wide", "guided"))
            or not np.array_equal(slot["truth"], plain["truth"])
            or not all(np.array_equal(slot["sparse"], c["sparse"]) for c in cases)
            or slot["sparse"][STRIPE].any() or not np.all(paint["truth"] == 1.)
            or not np.all(slot["truth"][STRIPE] == 1.5)):
        raise ValueError("expected the paired stripe controls")
    # The explanatory captions describe this particular experiment.
    for case in cases:
        for method in ("wide", "guided"):
            estimates = case[method][STRIPE]
            if method == "guided" and case is not plain:
                if estimates.any():
                    raise ValueError("guided estimate crossed a visible stripe")
            elif not estimates.any() or not np.allclose(estimates[estimates > 0], 1.):
                raise ValueError("unexpected depth proposal inside stripe")
    fig.text(40, 833, "B    색이 다른 홈과 평면에 그린 줄은 똑같이 보입니다", 30, MINT)
    fig.text(41, 878, "가운데 10열에는 깊이 표본이 없습니다. 그림은 중앙 96 × 40 화소를 3배로 확대했고, 오른쪽 수치는 10열 전체 2,400화소를 셌습니다.", 22, DIM)
    columns = ((311, "bgr", "영상과 깊이 표본"), (632, "truth", "기준 깊이 · 평가용"),
               (953, "wide", "색 미사용 추정"), (1274, "guided", "색 경계 사용 추정"))
    fig.text(44, 936, "합성 장면", 22)
    for x, key, label in columns:
        fig.text(x+144, 936, label, 22, WHITE, "center")
    fig.text(1735, 936, "중앙 10열의 추정 수", 21, WHITE, "center")
    titles = (("어두운 홈", "안쪽까지 1.5 m", "잘못된 추정을 보류"),
              ("평면의 어두운 줄", "전체가 1.0 m", "맞는 추정도 보류"),
              ("벽과 같은 색의 홈", "안쪽까지 1.5 m", "홈을 50 cm 얕게 추정"))
    for i, (data, (name, description, caption)) in enumerate(zip(cases, titles)):
        y = 963 + i*169
        fig.rect(36, y, 1848, 150, PANEL)
        fig.text(56, y+54, name, 24)
        fig.text(56, y+98, description, 21, DIM)
        for x, key, _ in columns:
            _tile(fig, data, key, x, y+15, detail=True)
        before, after = (np.count_nonzero(data[k][STRIPE]) for k in ("wide", "guided"))
        fig.text(1735, y+49, f"{before:,}  →  {after:,}", 27, WHITE, "center")
        fig.text(1735, y+101, caption, 21, MINT if not i else ERROR, "center")

    fig.text(40, 1507, "첫 두 장면의 영상과 깊이 표본은 완전히 같습니다. 색 경계가 보일 때 추정을 멈춰도 그 자리에 실제 홈이 있는지는 알 수 없습니다.", 23)
    fig.text(40, 1554, "마지막 장면에서는 색 경계가 없어 두 방법 모두 홈을 평면으로 추정했습니다. 빗금은 깊이를 알 수 없는 곳이며 빈 공간을 뜻하지 않습니다.", 22, DIM)
    fig.text(40, 1601, "배관 실험은 센서 시각과 외부 보정이 정확하고 로봇이 시야를 가리지 않는 조건입니다. 모든 오차는 합성 기준 깊이와 비교한 값입니다.", 21, DIM)


def render(root, output, font):
    report = json.loads((root / "report.json").read_bytes())
    entrance = "entrance-lidar-full"
    fig = Figure(font)
    _legend(fig)
    _entrance(fig, _case(root, entrance, report), report["cases"][entrance])
    _controls(fig, [_case(root, name, report) for name in ("slot", "paint", "same-color-slot")])
    fig.save(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--font", type=Path, required=True)
    args = parser.parse_args()
    render(args.root, args.output, args.font)
