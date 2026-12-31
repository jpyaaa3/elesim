"""Explain motor response and physical support on the public 1231 comparisons."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from . import go2_gen2_deadline_receive_report as review
from .go2_gen2_deadline_clip_clock import motor
from .go2_gen2_deadline_hind_height import feet, split_height
from .go2_gen2_deadline_transfer_pairs import require, source


def geometry(x, leg):
    """Use the original body state to project both writes on the same moving axis."""
    roll, pitch = np.deg2rad(x[:, 4:6]).T
    up = np.stack((-np.sin(pitch), np.sin(roll)*np.cos(pitch),
                   np.cos(roll)*np.cos(pitch)), axis=1)
    q = x[:, 20:32].reshape(-1, 3, 4).transpose(0, 2, 1)
    pos = feet(q)
    np.testing.assert_allclose(x[:, 3, None]+np.einsum("nk,nlk->nl", up, pos),
                               x[:, 46:56:3], atol=1.e-6, rtol=0.)
    changes = split_height(x[:, 3], up, pos)
    # Every single revolute coordinate enters only through sine and cosine.
    grad = np.stack([np.einsum("nk,nk->n", up, (feet(q+h)-feet(q-h))[:, leg])
                     for h in np.eye(3)*.001], axis=1)/(2*np.sin(.001))
    size = np.linalg.norm(grad, axis=1, keepdims=True)
    require((size > 1.e-6).all(), "undefined height axis")
    return -grad[:-1]/size[:-1], np.stack(
        [changes[k][:, leg] for k in ("base", "attitude", "joint")], axis=1)


def components(z, t, leg, intervention):
    x, torque, raw, issued, _, _ = motor(z)
    span = slice(t, t+24)
    require(leg in (2, 3) and 0 < t and t+24 <= len(torque)
            and torque[span].all() and (z["robust_phase"][span] == "decel").all(),
            "incomplete torque brake")
    y = z["robust_targets"][span]
    extra = z["cts_swing_extra"][span] if intervention else np.zeros((24, 12))
    native = z["cts_swing_base"][span] if intervention else y[:, 26:38]
    np.testing.assert_array_equal(native+extra, y[:, 26:38])
    states = x[t:t+25]
    parts = np.stack((20.*extra, 20.*native, 20.*y[:, 14:26], -20.*states[:-1, 20:32],
                      -.5*states[:-1, 32:44], issued[span]-raw[span], issued[span]), axis=1)
    axis, height = geometry(states, leg)
    return states, parts[:, :, leg::4], axis, height


def response(a, b, t, leg):
    x, before, axis, original = components(a, t, leg, False)
    y, after, _, trial = components(b, t, leg, True)
    np.testing.assert_array_equal(x[0], y[0])
    diff = after-before
    np.testing.assert_allclose(diff[:, :-1].sum(1), diff[:, -1], atol=1.e-12, rtol=0.)
    # Keep individual tick projections, including k+1, which reuses k's target.
    impulses = np.einsum("nkj,nj->nk", diff, axis).cumsum(0)*10.  # Nm ms
    heights = (trial-original).cumsum(0)*1000.
    toe = 46+3*leg
    np.testing.assert_allclose(heights.sum(1), (y[1:, toe]-x[1:, toe])*1000., atol=.002, rtol=0.)
    return impulses, heights, support(x[1:, 10:14], leg), support(y[1:, 10:14], leg)


def support(load, leg):
    """Fixed 10..240ms window. A toe touching alone need not carry a diagonal."""
    require(leg in (2, 3) and load.shape == (24, 4) and np.isfinite(load).all(),
            "bad contact window")
    own = load[:, leg] > 5.
    diagonal = own & (load[:, 3-leg] > 5.)
    both = own & np.roll(own, 1)
    both[0] = False
    confirmed = np.flatnonzero(both)
    lost = bool(confirmed.size and (~own[confirmed[0]+1:]).any())
    total = load.sum()
    require(total > 0., "missing support")
    return (int(own.sum())*10, int(diagonal.sum())*10, load[-1, leg],
            float(load[:, 2:].sum()/total*100.), "재이탈" if lost else "유지" if confirmed.size else "미확인")


def report(base, stage, inputs, suffixes):
    require(suffixes and len(set(suffixes)) == len(suffixes)
            and set(suffixes) <= set(review.pairs.SUFFIXES), "bad selection")
    review.contents(base/"v2-frozen1231/stage.sha256", stage)
    jobs, _, _ = review.pairs.frozen_jobs(base, inputs)
    review.check_model()
    forces, motion, contacts = [], [], []
    for suffix in suffixes:
        number = "1231"+suffix
        job = jobs[number]
        study, seed = job["spec"]["study"], job["spec"]["seed"]
        controls = review.original.baseline(base, seed)
        rows, samples = review.checked(base, suffix, controls, jobs, stage, inputs)
        scores, missing, _ = review.pairs.provenance(base, number, seed, job, study=study)
        require(not missing, "missing receipts")
        for scene in sorted(samples, key=lambda s: (rows[s]["arm"], rows[s]["key"], s)):
            r = rows[scene]
            with source(base/"v2-raw1206", controls[1]["parent"][scene]) as a, \
                    source(base/"v2-raw1231", scores[scene]) as b:
                u, h, old, new = response(a, b, r["release"], r["receive_leg"])
            label = "내림" if suffix[1] == "1" else "올림"
            key = f"|{seed}|{r['arm']} {r['key']}|{label}|"
            for age in (20, 40, 80, 110, 240):
                i = age//10-1
                tag = key+f"{age}|"
                forces.append(tag+"|".join(f"{v:+.3f}" for v in u[i])+"|")
                motion.append(tag+"|".join(f"{v:+.3f}" for v in (*h[i], h[i].sum()))+"|")
            changes = [review.pair(p, q, fmt) for p, q, fmt in
                       zip(old, new, ("", "", ".2f", ".2f", ""), strict=True)]
            contacts.append(key+"|".join(changes)+"|")
    return "\n".join([
        "# 1231 · 실제 뒷발 하중과 모터 출력", "",
        "검산한 대조 중 실제 모터 출력이 바뀐 경우만 표시한다. 첫 정지 후 10~240ms에 수신 발이 5N을 "
        "넘은 시간과 그 대각선 앞발도 동시에 5N을 넘은 시간을 합산했다. 뒤 하중 비율은 네 발 하중의 "
        "합에서 두 뒷발이 차지하는 비율이다. 유지 여부는 2틱 연속 5N 초과 이후 240ms까지의 관측이다. "
        "각 칸은 원본 → 변경 순이다.", "",
        "|시드|시작|방향|수신 발 ms|대각선 ms|240ms 수신 N|뒤 하중 %|2틱 이후|",
        "|---|---|---|---|---|---|---|---|", *contacts, "",
        "## 발바닥 높이 변화", "",
        "몸통 높이, 몸통 회전, 실제 관절 운동 순으로 10ms씩 분해했다. 각 값은 변경에서 원본을 뺀 mm다.",
        "", "|시드|시작|방향|ms|몸통|회전|관절|밑면 합|", "|---|---|---|---|---|---|---|---|", *motion, "",
        "## 수신 발을 내리는 방향의 토크 차이", "",
        "원본 자세에서 발 높이를 낮추는 관절공간 단위벡터에 두 시행의 토크 차이를 투영했다. "
        "정지 요청 시점부터 표시 시각 직전 출력까지 적분한 누적값이며 단위는 N·m·ms다. "
        "양수는 내리는 방향이다. 접지력이 아니다. CTS와 학습 출력 차이에는 바뀐 상태의 영향도 포함된다.",
        "", "|시드|시작|방향|ms|직접 보정|CTS|학습 보정|각도 피드백|속도 피드백|포화|합|",
        "|---|---|---|---|---|---|---|---|---|---|---|", *forces, ""])


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("base", type=Path)
    cli.add_argument("--stage", required=True)
    cli.add_argument("--inputs", required=True)
    cli.add_argument("--suffix", choices=review.pairs.SUFFIXES, action="append")
    args = cli.parse_args()
    print(report(args.base.resolve(), args.stage, args.inputs, args.suffix or review.pairs.SUFFIXES),
          end="")
