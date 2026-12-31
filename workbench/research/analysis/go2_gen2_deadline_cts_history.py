"""One CTS evaluation per observed brake frame, never a simulated trajectory."""
from argparse import ArgumentParser
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
from scipy.spatial.transform import Rotation
import torch
from elesim_sim.robot.go2.home_gait import diagonal
from elesim_sim.robot.go2.home_gait.equations import LEG_ORDER

from .go2_gen2_deadline_clip_clock import motor
from .go2_gen2_deadline_exposed_pairs import check_archive
from .go2_gen2_deadline_transfer_pairs import read, contents, require, source
from ..support.go2_gen2_deadline_register_pulse import REFERENCES

CTS = "3e102d0d5e69aebd25e071bcdd87637596561111f924b160ed5ceb0d5c70f400"


def assess(actor, z, t):
    obs, trace = z["robust_feedback"], z["trace"]
    _, torque, demand, issued, lower, upper = motor(z)
    window = z["trim_warm"][-20:, 6:10]
    ready = window[:, 2:].sum() >= .32*max(1., window.sum())
    require(t >= 12 and not t%2 and not obs[t, :3].any()
            and obs[t-1, 0] > 0. and not obs[t-1, 1] and obs[t-1, 2], "unexpected turn")
    right = bool(ready and obs[t-1, 2] < 0.)
    frames = np.zeros((1, 5, 45), dtype=np.float32)
    outputs = []
    for k in range(t-8, t+25, 2):
        if not torque[k]:
            break
        state = obs[k]
        sample = NS(omega=state[None, 9:12], rot=Rotation.from_euler("xyz", state[None, 3:6]).inv(),
                    q=state[None, 16:28], dq=state[None, 28:40])
        previous = trace[k-1, 27:39]
        def evaluate(action):
            probe = NS(frames=frames.copy(), action=action[None], diagonal_actor=actor)
            diagonal.predict(probe, sample, trace[k:k+1, :3], right)
            return probe
        baseline = evaluate(previous)
        if k >= t:
            error = np.max(np.abs(baseline.action[0]-trace[k, 27:39]))
            require(error < 5.e-6, ("different CTS output", k, error, right))
            # Convert only the previous tick's missed torque to the equivalent
            # previous action at fixed q,dq. Hold all other offsets unchanged.
            delta = (trace[k-1, 15:27]-trace[k-1, 3:15])[LEG_ORDER]/(20.*.25)
            change = np.clip(delta, -.04, .04)
            if change.any():
                modified = evaluate(previous+change)
                dgoal = (modified.cts-baseline.cts)[0]
                dtau = (np.clip(demand[k]+20.*dgoal, lower[k], upper[k])-issued[k])[LEG_ORDER]
                outputs.append((k-t, error, delta[2], change[2], np.abs(dgoal).max(),
                                dtau[2], np.abs(dtau).max()))
        frames = baseline.frames
    return outputs


def report(base):
    torch.set_num_threads(1)
    path = Path(diagonal.__file__).parent/"diagonal_cts.pt"
    contents(path, CTS)
    actor = torch.jit.load(str(path), map_location="cpu").eval()
    lines = ["# 1193 선회 제동에서 한 번의 CTS 입력을 바꾼 계산", "",
             "두 시드의 v10에서 전진 선회 중 정지한 장면만 골랐다. "
             "바로 전 10ms 틱에서 토크 제한으로 덜 전달된 양을 같은 관절각과 속도에서의 행동 차이로 환산했다. "
             "원래 5프레임의 마지막 직전 행동에만 성분별 ±0.04 이내로 더했다. "
             "각 행은 그 틱만 바꾸고 다음 계산은 다시 원래 기록을 사용한다. "
             "현재의 다른 보정은 고정했다. 하중 변화·성공 여부·연속 제어의 안전성을 입증하지 않는다.", "",
             "|시드|장면|시각 ms|원본 행동 최대 오차|왼앞 종아리 환산 차이|사용 차이|최대 관절 목표 차이 rad|왼앞 종아리 토크 차이 Nm|전 관절 최대 차이 Nm|",
             "|---|---|---|---|---|---|---|---|---|"]
    for i, number in enumerate(("119310", "119320"), 1):
        seed = 226100+i
        rows = read(base/("v2-control"+number)/"scores.json", REFERENCES[number]["scores"])["records"]["parent"]
        for mode, key in (("H", "WQ"), ("H", "WE"), ("G", "AQ")):
            r, = [v for v in rows.values() if v["key"] == key and v["arm"]["mode"] == mode]
            t = (r["tracking"]["pauses"] or [r["stop"]])[0]["release"]
            with source(base/"v2-raw1193", r) as z:
                case = check_archive(z, r, "parent", seed)
                require(case["reflect_current"] and not case.get("observation_lead") and not z["servo_gain"].size,
                        "unexpected inputs")
                output = assess(actor, z, t)
                if not output:
                    lines.append(f"|{seed}|{mode} {key}|포화 이력 없음|—|—|—|—|—|—|")
                for age, err, raw, used, target, calf, peak in output:
                    lines.append(f"|{seed}|{mode} {key}|{age*10}|{err:.2g}|{raw:+.4f}|{used:+.4f}|"
                                 f"{target:.5f}|{calf:+.4f}|{peak:.4f}|")
    return "\n".join(lines)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    print(report(parser.parse_args().base))
