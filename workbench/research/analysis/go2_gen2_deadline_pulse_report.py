"""Paired, signed, early deceleration response on the exposed 1193 panel."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
from statistics import median

import numpy as np
from scipy.spatial.transform import Rotation

from . import go2_gen2_deadline_axis_pairs as audit
from .go2_gen2_deadline_transfer_pairs import contents, read, require
from ..support.go2_gen2_deadline_axis_pulse import AxisPulse


def original(field, row, seed):
    with audit.pairs.source(field, row) as z:
        audit.check_archive(z, row, "parent", seed)
        t, fb, phase = z["robust_targets"], z["robust_feedback"], z["robust_phase"]
        p = AxisPulse("axis-plus")
        for i, y in enumerate(t):
            p.apply(i, phase[i], bool(y[1]), fb[i], y[26:38], y[14:26])
        start = next((a["release"] for a in row["tracking"]["pauses"]), row["stop"]["release"])
        require(start == p.start, "unexpected original stop")
        if p.first is None:
            return None
        k = p.first
        f = fb[k]
        states = z["rows"]
        obs = dict(gyro_rad_s=f[9:12].tolist(), rpy_rad=f[3:6].tolist(), loads_n=f[12:16].tolist(),
                   ground_n=p.forces[k].tolist())
        motors = {}
        for sign in (1, -1):
            cmd = t[k, 26:38] + sign*p.log[k] + t[k, 14:26]
            motors[sign] = audit._torque(cmd, states[k])-audit._torque(t[k, 38:50], states[k])
        return dict(k=k, age=k-start, observation=obs, motors=motors,
                    states=[audit.physical(r) for r in states[k+1:k+5]])


def load(base, suffix):
    seed, old, study, _ = audit.JOBS[suffix]
    job = "1197"+suffix
    name = "v2-control"+job
    path = base/"v2-review1197"/(name+".json")
    data = read(path)
    frozen = read(base/"v2-frozen1197/inputs.json", audit.registry.INPUTS)["jobs"][job]
    pin = audit.registry.REFERENCES[old]
    queue = base/"v2-deadline968"/name
    require(data["name"] == name and data["seed"] == seed and data["study"] == study
            and data["public"] is True and data["promote"] is False and data["reference_review"] == pin["review"]
            and data["reference"] == frozen["reference"] and data["review"] == read(queue/"result.json")["review"]
            and read(queue/"job.json")["require"] == [data["reference"]], "unverified server audit")
    log = contents(path.with_suffix(".log")).decode().split()
    require(log == [name, sha256(contents(path)).hexdigest(), str(sum(r["writer"]["first"] is not None
                                                                    for r in data["rows"]))], "wrong audit hash")
    scores, missing, plans = audit.provenance(base, job, seed, frozen, study=study)
    records = {r["scene"]:r for r in data["rows"]}
    require(not missing and records.keys() == scores.keys() and len(records) == len(data["rows"]) == 16,
            "missing or duplicate scenes")
    before = read(base/data["reference"]/"scores.json", pin["scores"])["records"]["parent"]
    for scene, r in records.items():
        row, prior = scores[scene], before[scene]
        ev = row["evidence"]
        group = "m2-weak" if r["arm"] == "H" else "m2-new"
        require(ev["code"] == frozen["code"] and ev["gpu"] == audit.pairs.GPU and ev["engine"] == prior["evidence"]["engine"]
                and plans[group] == (ev["job"], ev["plan"]) and row["checkpoint"] == prior["checkpoint"]
                and r["hashes"] == [prior["evidence"]["hash"], ev["hash"]]
                and r["key"] == row["key"] == prior["key"] and r["arm"] == row["arm"]["mode"] == prior["arm"]["mode"],
                "changed comparison")
        for role, result in (("original", prior), ("pulse", row)):
            require(r[role] == {k:result[k] for k in (*audit.pairs.FIELDS, "ticks")}
                    and all(type(r[role][k]) is bool for k in audit.pairs.FLAGS), "incorrect scores")
        audit.compare_screen(prior, row, r["writer"])
    return before, records


def pair(expected, positive, negative):
    require(positive["original"] == negative["original"] and positive["scene"] == negative["scene"]
            and positive["hashes"][0] == negative["hashes"][0], "changed reference")
    if expected is None:
        require(all(r["writer"]["first"] is r["writer"]["trigger"] is r["observation"] is None
                    and r["torque_delta_nm"] is None and not r["after"] for r in (positive, negative)),
                "unexpected intervention")
        return None
    o = expected["observation"]
    f = np.array(o["ground_n"])
    observed = Rotation.from_euler("xyz", o["rpy_rad"]).as_matrix()[:2]
    omega = observed @ o["gyro_rad_s"]
    require(np.linalg.norm(omega) > 0. and np.linalg.norm(f) > 0., "zero projection")
    axis = (omega @ observed)/np.linalg.norm(omega)
    for sign, r in ((1, positive), (-1, negative)):
        require(r["writer"]["trigger"] == expected["k"]
                and r["writer"]["first"] in (None, expected["k"], expected["k"]+1)
                and all(o[key] == r["observation"][key] for key in ("rpy_rad","loads_n","gyro_rad_s"))
                and len(r["after"]) == 4, "unpaired trigger or incomplete 40 ms follow-up")
        np.testing.assert_allclose(r["observation"]["ground_n"], sign*f, atol=1.e-10, rtol=0.)
        np.testing.assert_allclose(r["torque_delta_nm"], expected["motors"][sign], atol=8.e-6, rtol=0.)
    response, relative = [], []
    for j, (a, b) in enumerate(zip(positive["after"], negative["after"], strict=True)):
        require(a["j"] == b["j"] == j+1 and a["original"] == b["original"] == expected["states"][j],
                "unpaired state")
        def diff(key):
            return .5*(np.array(a["pulse"][key])-np.array(b["pulse"][key]))
        response.append((float(axis @ diff("gyro_rad_s")), float(f @ diff("loads_n")/np.linalg.norm(f))))
        # Keep the originally registered ground-force projection. The
        # normal-load magnitude increases on a downward (-Z) request.
        def change(entry):
            def minus_original(key):
                return np.array(entry["pulse"][key])-np.array(entry["original"][key])
            return (float(axis @ minus_original("gyro_rad_s")),
                    float(-f @ minus_original("loads_n")/np.linalg.norm(f)))
        relative.append((change(a), change(b)))
    require(np.isfinite(response).all() and np.isfinite(relative).all(), "invalid physical response")
    lost = [any((np.abs(f)>1.e-10) & (np.asarray(r["after"][0]["pulse"]["loads_n"])<=7.))
            for r in (positive, negative)]
    residual = np.asarray(positive["torque_delta_nm"])+np.asarray(negative["torque_delta_nm"])
    return dict(age=expected["age"], response=response, relative=relative, lost=lost, asymmetric=bool(max(abs(residual))>1.e-5),
                peak=max(abs(np.array(positive["torque_delta_nm"]))))


def report(base):
    lines = ["# 1197 공개 제동 부호 대조", "",
             "같은 16개 공개 장면을 두 학습 시드별로 재생했다. 처음 감속할 때 한 번만 20ms 동안 수직력 배분 방향을 바꿨다. "
             "정은 각속도 감쇠 요청, 역은 반대 부호다. 기울기가 커지면서 지지 조건을 만족할 때만 적용했다. "
             "학습 가중치와 순항은 원본 그대로다. 이 대조로 후보를 승격하지 않는다.", "",
             "변화량은 (정−역)/2다. 개입 직전 자세를 기준으로 각속도를 수평 회전 방향에, 발 하중을 지면에 가하는 수직력 요청 방향에 투영했다. "
             "각속도는 음수가 감쇠 방향이다. 최초 집계에서 하중 부호를 뒤집어 읽은 오류를 바로잡았다. "
             "지면에 더 세게 누르는 힘은 −Z이고 발 하중은 절댓값이다. 최초 투영값(지면 방향)을 남기고 부호를 바꾼 반력 방향이 양수인지 확인한다. "
             "단순 부호 일치에는 미세한 수치 차이도 포함된다. "
             "미개입은 응답 집계에서만 제외했다. 양쪽 부호의 원본 첫 관절 출력, 물리 기록과 계획을 대조했다."]
    for first, second in (("10","11"), ("20","21")):
        seed = audit.JOBS[first][0]
        prior, pos = load(base, first)
        previous, neg = load(base, second)
        require(previous == prior and pos.keys() == neg.keys() == prior.keys(), "different draws")
        active = {}
        for scene, row in prior.items():
            original_row = original(base/"v2-raw1193", row, seed)
            result = pair(original_row, pos[scene], neg[scene])
            if result is not None:
                active[scene] = result
        n = len(active)
        require(n > 0, "no physical intervention")
        counts = [sum(r["lost"][i] for r in active.values()) for i in (0,1)]
        lines += ["", f"## 시드 {seed}", "", f"개입 {n}/16, 미개입 {16-n}/16. "
                  f"정·역 첫 토크 차이가 대칭에서 0.00001N·m 넘게 벗어난 장면은 {sum(r['asymmetric'] for r in active.values())}개다. "
                  f"보정 대상 발 하나 이상이 10ms 뒤 7N 이하인 장면은 정 {counts[0]}개, 역 {counts[1]}개다.", "",
                  "|경과|각속도 중앙값 rad/s|감쇠|지면 방향 N|반력 방향 N|의도한 하중 변화|동시 일치|",
                  "|---|---|---|---|---|---|---|"]
        for k in range(4):
            w, f = np.array([r["response"][k] for r in active.values()]).T
            lines.append(f"|{10*(k+1)}ms|{median(w):+.6f}|{sum(w<0)}/{n}|{median(f):+.4f}|{median(-f):+.4f}|{sum(f<0)}/{n}|"
                         f"{sum((f<0)&(w<0))}/{n}|")
        lines += ["", "같은 장면의 원본 대비 변화도 별도로 계산했다. 두 번째 열부터 각 열은 20ms 시점이다. "
                  "역방향의 변화량도 정방향의 기준축으로 표시한다.", "",
                  "|부호|각속도 중앙값 rad/s|원본보다 감쇠|반력 방향 중앙값 N|원본보다 증가|", "|---|---|---|---|---|"]
        for sign, label in enumerate(("정","역")):
            w, f = np.array([r["relative"][1][sign] for r in active.values()]).T
            lines.append(f"|{label}|{median(w):+.6f}|{sum(w<0)}/{n}|{median(f):+.4f}|{sum(f>0)}/{n}|")
        lines += ["", "|장면|개입|정 최대 토크 변화 N·m|20ms 각속도 변화 rad/s|반력 방향 N|원본→정→역 통과|",
                  "|---|---|---|---|---|---|"]
        for s in sorted(prior, key=lambda s:(pos[s]["arm"],pos[s]["key"])):
            r = active.get(s)
            effect = "미개입|—|—|—"
            if r:
                w, f = r["response"][1]
                effect = f"+{r['age']*10}ms|{r['peak']:.5f}|{w:+.6f}|{-f:+.4f}"
            flags = "→".join("○" if x["passed"] else "×" for x in (prior[s],pos[s]["pulse"],neg[s]["pulse"]))
            lines.append(f"|{pos[s]['arm']} {pos[s]['key']}|{effect}|{flags}|")
        lines += ["", "|제어|통과|회복|상실|균형|기능 기립|명령|보호 종료|", "|---|---|---|---|---|---|---|---|"]
        for label, rec in (("원본",prior), ("정",pos), ("역",neg)):
            rows = [r if label=="원본" else r["pulse"] for r in rec.values()]
            results = [("통과" if prior[s]["passed"] else "실패", r["passed"]) for s,r in zip(rec,rows,strict=True)]
            values = [sum(bool(x[k]) for x in rows) for k in ("passed","balance","stand","command","fault")]
            lines.append(f"|{label}|{values[0]}/16|{results.count(('실패',True))}|{results.count(('통과',False))}|"
                         +"|".join(map(str,values[1:]))+"|")
    return "\n".join(lines+["", "H는 감싸기 1kg 재출발, G는 그리퍼 500g 급전환이다. "
                            "시뮬레이션에서의 단발 응답이며, 반복 제동의 성능과 실기 안정성은 검증하지 않았다.", ""])


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("base", type=Path)
    print(report(cli.parse_args().base.resolve(strict=True)), end="")
