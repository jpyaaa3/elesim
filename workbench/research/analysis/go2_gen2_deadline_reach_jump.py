"""Reconstruct the largest RR knee request change in the lost 1206 reverse stop."""
from argparse import ArgumentParser
from io import BytesIO
import json
from pathlib import Path

import numpy as np

from .go2_gen2_deadline_floor_clock import STAND, angles, geometry, rotation
from .go2_gen2_deadline_rehost_report import baseline, contents, read, require, source
from .go2_gen2_deadline_settle_loss import measure


STAND_FILE = (Path(__file__).resolve().parents[3]/"payload/runtime/docker/sim/app/elesim_sim"
              /"robot/go2/home_gait/loaded_stand.npz")


def weights(loads):
    """Replaying from the position-control entry retains the slow decay."""
    require(len(loads) and np.isfinite(loads).all(), "invalid load history")
    u = 0.
    result = []
    for value in np.clip((15.-np.asarray(loads))/10., 0., 1.):
        u = max(float(value), u-.20)
        result.append(u)
    return np.array(result)


def damper(f, kp):
    """Horizontal braking component of the RR calf goal in guarded settlement."""
    available = np.maximum(f[12:16]-5., 0.)
    demand = 105.*f[6:8]
    speed = np.linalg.norm(demand)
    magnitude = min(.25*available[3], speed*available[3]/max(available.sum(), 1.))
    # Bound every row of J by the full leg span and reject a saturated sample.
    require(.53*magnitude < .06*min(kp), "would need the nonlinear damper limit")
    fx, fy, fz = rotation(f[3:6]).T @ np.r_[magnitude*demand/max(speed, 1.e-8), 0.]
    hip, thigh, calf = f[19:28:4]
    return -.213*(np.cos(thigh+calf)*fx +
                  np.sin(thigh+calf)*(np.sin(hip)*fy-np.cos(hip)*fz))/kp[11]


def replay(z, row, ref):
    release = row["stop"]["release"]
    m = measure(z, release)
    k = m["peak"]
    x, f, y = z["rows"], z["robust_feedback"], z["robust_targets"]
    case = json.loads(str(z["case"]))
    entry = release+int(np.flatnonzero(y[release:, 1])[0])
    require(case["reverse_stop"] == dict(mode="transfer", power=2., short_swing=True)
            and case["reverse_turn"] and f[release-1, 0] < 0. and not case.get("floor_return")
            and (y[entry:k+1, 1] == 1.).all() and k-1-entry >= 32
            and np.array_equal(f[entry:k+2, 15], x[entry:k+2, 13])
            and np.array_equal(f[k-1:k+2, 27], x[k-1:k+2, 31])
            and np.array_equal(f[k-1:k+2, 40:52], x[k-1:k+2, 44:56])
            and m["loads"][0] > 5. >= m["loads"][1], "wrong reverse-stop route or clock")
    target = geometry(ref, {"rows": x, "robust_feedback": f}, entry, 3)[0]
    stance = ref["feet"][3]
    bias = z["stand"][11] - angles(stance, 3)[2]
    u = weights(f[entry:k+1, 15])[-2:]
    d, damping = [], []
    for i in (k-1, k):
        # No quiet-stance trim at these two samples. Recheck before using this identity.
        require(np.linalg.norm(f[i, 9:12]) > .15, "possible stand trim")
        local = rotation(f[i, 3:6]).T @ (target-x[i, 1:4])
        shift = np.clip(local-stance, -.05, .05)
        shift[2] = min(0., shift[2])
        d.append(shift)
        damping.append(damper(f[i], ref["kp"]))

    def goal(index, weight):
        return angles(stance+weight*d[index], 3)[2]+bias

    # Move the observed pose first, then change only the floor blend.
    a, held, b = goal(0, u[0]), goal(1, u[0]), goal(1, u[1])
    terminal = z["terminal_trace"]
    raw = terminal[np.isin(terminal[:, 0], [k-1, k]), 38]
    error = raw - np.array([a,b]) - damping
    require(np.max(abs(error)) < 1.e-6, "unexplained pre-terminal position request")
    terms = np.array([held-a, b-held, damping[1]-damping[0], error[1]-error[0], *m["terms"][1:]])
    np.testing.assert_allclose(terms.sum(), m["change"], rtol=0., atol=1.e-12)
    return dict(peak=k, entry=entry, goal=np.degrees(m["change"]), terms=np.degrees(terms),
                loads=m["loads"], u=u, shift=1000*u[:, None]*np.array(d),
                gap=1000*np.ptp(f[k-1:k+1, 42:52:3], axis=1),
                motion=np.degrees(np.diff(x[k-1:k+2, 31])), error=np.max(abs(error)))


def report(base):
    _, records = baseline(base, 226102)
    row, = [r for r in records["parent"].values() if r["key"] == "SQ" and r["arm"]["mode"] == "H"]
    require(records["off"][row["scene"]]["passed"] and not row["passed"]
            and row["fault"] == "unloaded_stand", "unexpected outcome")
    inputs = read(base/"v2-raw1206/jobs-control120620b0/optimized/manifest.json")["inputs"]["research"]
    for name in ("go2_compound_finish.py", "go2_repair_finish.py", "go2_compound_trial.py",
                 "go2_gen2_stance_load.py"):
        contents(base/"v2-tail1208/frozen"/name, inputs[name]["sha256"])
    with np.load(BytesIO(contents(STAND_FILE, STAND)), allow_pickle=False) as ref, \
            source(base/"v2-raw1206", row) as z:
        data = replay(z, row, ref)
    k, loads = data["peak"], data["loads"]
    lines = ["# 1210 · 후진 선회 정착 중 오른뒷발 지면 보정 재구성", "",
             f"공개 1206의 226102 시드에서 1kg을 감싼 후진 선회 한 건을 분석했다. 마지막 정지의 "
             f"위치 제어 진입({data['entry']}틱)부터 하중 이력을 재생했다. 10ms마다 하중이 5N 이하면 "
             "가중치가 즉시 1이 되지만, 하중이 회복될 때는 한 번에 최대 0.2씩만 감소한다.", "",
             "|명령 틱|직전 관측 하중 N|가중치|네 발 높이 차 mm|몸통 기준 보정 x·y·z mm|벡터 길이 mm|",
             "|---|---|---|---|---|---|"]
    for i, delta in enumerate(data["shift"]):
        xyz = " · ".join(f"{v:+.2f}" for v in delta)
        lines.append(f"|{k-1+i}|{loads[i]:.2f}|{data['u'][i]:.4f}|{data['gap'][i]:.2f}|"
                     f"{xyz}|{np.linalg.norm(delta):.2f}|")
    pose, gain, damping, residual, terminal, learned = data["terms"]
    lines.extend(["", f"최종 무릎 위치 목표는 {data['goal']:+.4f}° 바뀌었다. 직전 가중치를 고정한 채 "
                  f"자세만 갱신한 효과는 {pose:+.4f}°, 그 자세에서 가중치를 갱신한 효과는 {gain:+.4f}°였다. "
                  f"수평 감쇠 {damping:+.4f}°, 계산 잔차 {residual:+.6f}°, 말단 보정 {terminal:+.4f}°, "
                  f"직접 학습 보정 {learned:+.4f}°를 더하면 기록된 변화와 일치한다. "
                  f"말단 보정 전 목표의 최대 재구성 오차는 {data['error']:.2e}rad였다.", "",
                  f"{k}틱에 하중 {loads[1]:.2f}N을 **먼저 관측하고** 명령을 냈다. 이때까지 직전 10ms 동안 "
                  f"무릎은 실제로 {data['motion'][0]:+.4f}° 움직였고, 그 명령을 낸 다음 10ms 동안 "
                  f"{data['motion'][1]:+.4f}° 움직였다. 다음 하중은 {loads[2]:.2f}N이었다.", "",
                  "저하중에 반응해 이전 발 배치를 향한 수평·수직 보정을 동시에 복원하면서 목표가 튀었다. "
                  "보정 벡터 길이는 실제 발 이동거리나 지면과의 간격을 뜻하지 않는다. 이 분해는 현재 한 틱의 "
                  "계산을 설명한다. 앞선 하중 소실의 원인과 보정 변경 후의 회복 여부는 확정하지 않는다.", ""])
    return "\n".join(lines)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("base", type=Path)
    print(report(cli.parse_args().base.resolve()), end="")
