"""Compare same-colour panel observations from the synthetic wrist study."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from .slam_quality_figure import DIM, ERROR, MINT, PANEL, WHITE, Figure


def draw(root, output, font):
    report = json.loads((root/"report.json").read_text())
    cases = report["cases"]
    sheet = cv2.imread(str(root/"views.png"))
    if (sheet is None or sheet.shape != (960, 960, 3)
            or len({cases[k]["lidar_sha256"] for k in ("gap", "one", "flush")}) != 1
            or cases["one"]["bgr_sha256"] != cases["flush"]["bgr_sha256"]
            or cases["one"]["bgr_sha256"] == cases["gap"]["bgr_sha256"]):
        raise ValueError("unmatched sensor controls")
    centres = np.array(report["camera_centres_m"])
    if (centres.shape != (21, 3) or not np.allclose(
            centres[::10] - centres[0], [[0, 0, 0], [.065, 0, 0], [.13, 0, 0]])):
        raise ValueError("unexpected camera motion")
    fig = Figure(font)
    fig.text(52, 57, "띄엄띄엄 찍힌 점들이 같은 물체에 속할까?", 48)
    fig.text(52, 124, "고정된 라이다와 13 cm 전진한 손목 카메라  /  합성 실험  /  ZED 깊이 미사용", 28, DIM)
    fig.text(52, 180, "관측 조건", 25, MINT)
    for i, name in enumerate(("시작", "65 mm 전진", "130 mm 전진")):
        fig.text(490+i*400, 180, name, 24, WHITE, "center")
    fig.text(1520, 180, "잘못 묶은 점 쌍", 25, MINT)
    rows = [("parallax", "겹쳐 보인 두 판", "움직이면 분리됨"),
            ("gap", "15 mm 틈", "라이다가 놓친 틈"),
            ("flush", "맞붙인 두 판", "경계가 안 보임"),
            ("one", "하나의 판", "비교 기준")]
    for row, (key, title, detail) in enumerate(rows):
        y = 215+308*row
        data = cases[key]["lidar"]
        before, after = data["first"], data["consensus"]
        if before["eligible"] != after["eligible"]:
            raise ValueError("pair populations differ")
        fig.rect(36, y, 1848, 294, PANEL)
        fig.text(55, y+91, f"{row+1:02}", 24, MINT)
        fig.text(55, y+144, title, 29)
        fig.text(55, y+203, detail, 23, DIM)
        for i in range(3):
            raw = sheet[row*240:(row+1)*240, i*320:(i+1)*320]
            x = 298+i*400
            fig.rgb[y+3:y+291, x:x+384] = cv2.resize(raw[..., ::-1], (384, 288),
                                                     interpolation=cv2.INTER_NEAREST)
        fig.text(1520, y+55, "첫 영상  →  여러 시점", 23, DIM)
        fig.text(1520, y+121, f'{before["false_links"]}  →  {after["false_links"]}', 42,
                 ERROR if after["false_links"] else MINT)
        fig.text(1520, y+191, f'비교한 점 쌍  {after["eligible"]}개', 24)
        fig.text(1520, y+241, f'맞게 묶은 쌍  {after["correct_links"]}개', 24)
    fig.text(52, 1484, "노란 점은 각 영상에서 라이다 표면과 투영 깊이가 맞는 표본입니다. 같은 색으로 이어진 영역에 함께 들어가는지 확인했습니다.", 24, DIM)
    fig.text(52, 1538, "아래 세 장면의 원본 라이다 점군은 같습니다. 맞붙인 두 판과 하나의 판은 21장의 영상까지 같아 구분할 수 없습니다.", 25)
    fig.text(52, 1594, "첫 장과 2 cm 이상 떨어진 세 시점 이상에서 함께 보인 쌍을 비교했습니다. 같은 영역이라는 표가 80% 이상이면 연결 후보로 둡니다.", 23, DIM)
    fig.save(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--font", type=Path, required=True)
    draw(**vars(parser.parse_args()))
