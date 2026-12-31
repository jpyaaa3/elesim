"""Small, data-only handoff of the first public Gen2 study, without deployment.

CPU replay starts at delivered observations and recorded pre-residual targets.
No code from an evidence folder, checkpoint path or handoff is imported.
"""
from argparse import ArgumentParser
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import scipy
from scipy.spatial.transform import Rotation


ROOT = Path(__file__).resolve().parents[3]
SIM = ROOT/"payload/runtime/docker/sim/app"
if __name__ == "__main__":
    sys.path.insert(0, str(SIM))

from . import go2_gen2_deadline_block as block
from . import go2_gen2_deadline_map as judge
from .go2_robust_acceptance_registry import digest, fingerprint, require
from ..experiments import go2_gen2_deadline as policy
from ..experiments import go2_robust_control as control
from ..experiments.go2_gen2_deadline_contract import ANCHOR, SEEDS, UPDATES, V10
from ..experiments.go2_gen2_deadline_training_eval import bind
from ..support.go2_gen2_stage_two_dispatch import IMAGE, PATHS


# Fixed independent anchors, not obtained from the directory being verified.
PAIR = "0334b166be66074380ff3353b799068ef9955da2926bf32f8db4d7b9091caf4c"
BLOCK = "3bee1dcafe75a4916cbacbc42e74a156baab9b408e224feac045d61652e920e1"
SCREEN = "27029df08cf461f8279c3809e1227ccb059d349d7aa6f7df65ef283aa386d633"
RUNNER = "ffb844d04f8fa8698206c5b48d371e502c9c2a4c527870ea4b7b84e39ea512c7"
TURN = "6d4244b1adfd4766695473bbdc7988f9c6cded7280a9b3f8bfaf3677aac5460c"
CARRY = "e337b8434e5f4a6a5b2858cbbc138f0a7f50610a86dac5b32e52b17703cf6e83"
AUDIT = "v2-block-audit-full/block.json"
WORKER = "v2-dev994/dr226102/worker"
STUDY = "v2-screen9942"
FIELD = block.SERVER/"go2-gen2-v2-field413"
STAND = ROOT/judge.STAND_FILE
BASIS = "elesim_sim/robot/go2/home_gait/"
PUBLIC = ("pulse", "restart")
PARENT = "dr226102-v10"
REPLAY_KEYS = ("rl_sensors","rl_index","rl_early","rl_options","robust_policy_raw","robust_targets")


def _signed(path, expected):
    block._pin(path,expected)
    return block._read(path)


def _identity(path, pin, seed, generation, role, server):
    spec = bind(path, pin, seed)
    actor = policy.Actor(spec)
    require(actor.updates == generation and not actor.sigma and path.name == Path(server).name,
            "wrong generation or exploration")
    return dict(role=role, seed=seed, generation=generation, sha256=pin, server=server,
                bytes=path.stat().st_size, copy="weights/"+path.name, anchor_sha256=ANCHOR[seed])


def _frozen(previous, child):
    with np.load(previous,allow_pickle=False) as src, np.load(child,allow_pickle=False) as dst:
        for key in ("actor","critic"):
            require(np.array_equal(src[key][list(policy.FROZEN)], dst[key][list(policy.FROZEN)]),
                    "changed frozen "+key+" row")


def _lineage(root):
    status = _signed(root/"v2-pair787/status.json",PAIR)
    report = _signed(root/AUDIT,BLOCK)
    records = {(r["branch"],r["update"]):r for r in report["results"]}
    require(status["promote"] is False and status["training_only"] and report["complete"]
            and not report["missing"] and report["training_only"] and not report["promote"]
            and report["ticks"] == 307200 and len(records) == len(report["results"]) == 24,
            "incomplete first-block audit")
    weights, history = {}, []
    for seed in SEEDS:
        stem = f"dr{seed}"
        relative = f"jobs-brake780-{stem}/optimized/work/trials/results/{stem}-v10.npz"
        source = str(FIELD/relative)
        start = block._local(root,source)
        pin = V10[seed]
        require(pin == status["weights"][stem],"unregistered parent")
        weights[start.stem] = _identity(start,pin,seed,10,"research_baseline",source)
        previous = {f"{kind}{seed}":(start,pin) for kind in ("dr","nom")}
        for u,step in enumerate(UPDATES):
            ctx = block._context(root,seed,u)
            for tag in previous:
                raw = ctx["actors"][tag]
                rec = records[tag,u]
                binding = ctx["bindings"][tag]
                parent, old = previous[tag]
                path = block._local(root,raw["path"])
                kit = ctx["kit"]
                require(block._local(root,binding["parent"]) == parent
                        and ctx["checks"][parent] == binding["pin"] == old == raw["parent"] == rec["parent"]
                        and path.name == f"{tag}-v{11+u}.npz"
                        and rec["generation"] == u+11 and rec["seed"] == seed
                        and rec["steps"] == step.budget == raw["steps"] == binding["planned"]
                        and rec["plan"] == binding["schedule"] == ctx["checks"][kit/(tag+".json")]
                        and rec["review"] == ctx["state"]["review"]
                        and rec["replay"] == ctx["review"][kit/(tag+".replay.json")]
                        and rec["child"] == ctx["review"][path] == raw["pin"],
                        "broken audited chain "+path.name)
                history.append(dict(kit=kit.name, branch=tag, update=u, server=raw["path"],
                                    **{k:rec[k] for k in ("plan","parent","child","steps","review","replay",
                                                         "channels","early","faults","reserve","cuts")}))
                previous[tag] = path,raw["pin"]
                if u == 5:
                    role = "dr_child" if tag.startswith("dr") else "nominal_control"
                    weights[path.stem] = _identity(path,raw["pin"],seed,16,role,raw["path"])
                    _frozen(start,path)
    require(len(weights) == len({w["sha256"] for w in weights.values()}) == 6,
            "unexpected handoff inventory")
    for row in weights.values():
        row["source"] = str(block._local(root,row["server"]).relative_to(root))
    return weights,history


def _example(root, group, review, stand):
    """Two predetermined WQ records, with public receipt and existing motion gates."""
    job = "screen9942"+group
    mark = root/STUDY/(job+".capture.ok")
    captures = block._marks(root,mark,review[mark])
    plan = root/job/"plans/d2.json"
    td = root/("jobs-"+job)/"optimized/work/trials"
    manifest = td.parent.parent/"manifest.json"
    receipt = td/"receipt.json"
    files = block._read(receipt)["files"]
    info = judge._binding(td,captures[plan],files,{"dr226102_v10":V10[226102]})
    require(info["image"] == IMAGE and info["manifest_sha256"] == captures[manifest]
            and captures[td/"engine.json"] == block.ENGINE and block._read(receipt)["accepted"]
            and judge.NATIVE in block._read(td/"engine.json").values(), "changed public engine")
    name = f"actor-screen-{group}-WQ"
    case, = [c for c in block._read(plan) if c["name"] == name]
    case["boot"] = True
    file = td/"results"/(name+".npz")
    pin = block._pin(file,files[file.name])
    with np.load(file,allow_pickle=False) as z:
        require(str(z["plan_hash"]) == captures[plan] and case == json.loads(str(z["case"]))
                and case["split"] == "screen" and case["robust"]["sha256"] == V10[226102]
                and case["robust"]["deadline"] == policy.VERSION and int(z["rl_updates"]) == 10
                and case["key"] == "WQ" and "ablate" not in case, "changed public record")
        result = judge.score(case,z,stand)
    example = dict(file=str(file.relative_to(root)), sha256=pin, plan=str(plan.relative_to(root)),
                   plan_sha256=captures[plan], manifest=str(manifest.relative_to(root)),
                   manifest_sha256=captures[manifest], receipt_sha256=captures[receipt],
                   gpu=info["gpu_uuid"], checkpoint=PARENT, ticks=result["ticks"],
                   passed=result["passed"], first_violation=result["first_violation"])
    return example,block._read(manifest)["inputs"]


def _protocol(root):
    review = block._marks(root,root/STUDY/"review.ok",SCREEN)
    launcher = root/STUDY/"files.sha256"
    block._marks(root,launcher,review[launcher])
    block._pin(STAND,judge.STAND)
    with np.load(STAND,allow_pickle=False) as data:
        stand = dict(data)
    examples, inputs = {}, {}
    for group in PUBLIC:
        example, actual = _example(root,group,review,stand)
        examples[group] = example
        current = {k:actual[k] for k in PATHS}
        require(not inputs or inputs == current, "inconsistent public environment")
        inputs = current
    modules = _signed(root/STUDY/"modules.json",review[root/STUDY/"modules.json"])
    for name,pin in modules.items():
        require(Path(name).name == name and inputs["research"][name]["sha256"] == pin,
                "changed worker module")
        block._pin(root/WORKER/name,pin)
    return examples,inputs,stand


def _source_files():
    files = [Path(__file__).resolve(),Path(judge.__file__),Path(block.__file__),
             ROOT/"workbench/research/support/go2_gen2_criteria.py"]
    modules = ("go2_gen2_deadline", "go2_gen2_actor", "go2_robust_actor", "go2_robust_control",
               "go2_gen2_deadline_training_eval", "go2_gen2_deadline_contract", "go2_arm_settle",
               "go2_repair_finish", "go2_compound_finish", "go2_lateral_damping")
    files += [ROOT/"workbench/research/experiments"/(k+".py") for k in modules]
    files += [SIM/BASIS/"equations.py",SIM/"elesim_sim/robot/go2/locomotion/kinematics.py"]
    return {str(f.relative_to(ROOT)):block._pin(f) for f in files}


def _external(root,inputs):
    """Retain the source manifest as the inventory. Do not copy executables/configs."""
    scripts = block._marks(root,root/"v2-runsel994/stage.sha256",RUNNER)
    entry = root/STUDY/"run.sh"
    launcher = block._marks(root,root/STUDY/"files.sha256")
    require(RUNNER in entry.read_text() and entry in launcher,"wrong acquisition source")
    for name in ("go2_gen2_actor.py","go2_gen2_deadline.py","go2_arm_settle.py"):
        block._pin(ROOT/PATHS["research"]/name,inputs["research"][name]["sha256"])
    fixed = {}
    for name,pin in (("v2-carry940",CARRY),("v2-diag961",TURN),("v2-turn965",TURN)):
        path = name+"/recipe.json"
        recipe = _signed(root/path,pin)
        require(not recipe["training"] and not recipe["promote"],"wrong study")
        for module,expected in recipe["replacements"].items():
            if module not in ("go2_compound_trial.py","go2_gen2_phase_worker.py"):
                require(inputs["research"][module]["sha256"] == expected,"changed fixed adjustment")
                block._pin(ROOT/PATHS["research"]/module,expected)
                fixed[module] = expected
    assets = {k:v for k,v in inputs["sim_source"].items() if k.startswith(BASIS)}
    for name in ("diagonal_cts.pt","loaded_stand.npz","controller.py","equations.py"):
        block._pin(SIM/BASIS/name,assets[BASIS+name]["sha256"])
    sections = {}
    for key,base in PATHS.items():
        source = FIELD/"engine-input" if key=="engine" else FIELD/"turn965control"/base
        local = root/"engine-input" if key=="engine" else ROOT/base
        unresolved,overlay = {},[]
        for name,desc in inputs[key].items():
            require(not Path(name).is_absolute() and ".." not in Path(name).parts,"unsafe input")
            def matches(path):
                return (path.is_file() and not path.is_symlink() and path.stat().st_size == desc["bytes"]
                        and fingerprint(path)==desc["sha256"])
            if key=="research" and matches(root/WORKER/name):
                overlay.append(name)
            elif not matches(local/name):
                unresolved[name]=desc
        sections[key] = dict(entries=len(inputs[key]), contents=digest(inputs[key]),
                             server_template=str(source), local_base=base if key!="engine" else None,
                             public_worker=overlay, external_or_changed=unresolved)
    return dict(fixed=fixed, recipes={"v2-carry940":CARRY,"v2-diag961":TURN,"v2-turn965":TURN},
                engine=inputs["engine"], engine_log_sha256=block.ENGINE, native=judge.NATIVE,
                image=IMAGE, assets=assets, original_inputs=sections, overlay=WORKER,
                registration=str(entry.relative_to(root)), launcher_sha256=launcher[entry],
                stage_sha256=RUNNER,
                archived_driver={str(k.relative_to(root)):v for k,v in scripts.items()})


def _settings(stand):
    return dict(physics_ms=10, substeps=4, residual_hz=50, servo_hz=100,
                placement_kp=stand["kp"].tolist(), placement_kd=stand["kd"].tolist(),
                walk_kp=20., walk_kd=.5, motor_limit_nm=23.5, no_load_rad_s=30.,
                leg_order=control.LEG_ORDER.tolist(), residual_rad=control.LIMIT,
                max_step_rad=control.SLEW, exploration_sigma=0., shape=list(policy.parent.SHAPE),
                features=list(policy.parent.FEATURES), channels=list(policy.parent.base.CHANNELS),
                normalizers=["go2_robust_actor.Actor.features","go2_gen2_actor.Actor.features"],
                clipped_features=[-1,1], updated_rows=list(policy.ACTIVE), frozen_rows=list(policy.FROZEN),
                gates=dict(airborne_below_n=1, airborne_ticks=10, min_body_m=.20, max_tilt_rad=.55,
                           stop_on_controller_fault=True),
                writer="D2", deadline=policy.VERSION, anchor="original DR v10 translate",
                checkpoint_format=2, stand_sha256=judge.STAND)


def _controller(spec, feet):
    # The research checkout predates the worker's extra dispatch branch.
    # Install its verified Actor in the otherwise empty controller before tick 0.
    ctl = control.RobustControl(dict(mode="zero"),feet)
    ctl.actor = policy.Actor(spec)
    require(not ctl.actor.sigma and ctl.intervention is None,"non-deterministic control")
    return ctl


def _replay(spec, z, feet):
    ctl = _controller(spec, feet)
    inputs = (z[k] for k in ("robust_feedback","rl_sensors","robust_phase","robust_targets"))
    for tick,(f,arm,phase,target) in enumerate(zip(*inputs,strict=True)):
        require(arm[0] == arm[1] == target[0] == tick and target[1] in (0,1),"unexpected replay clock")
        a = arm.astype(np.float32)
        ctl.actor.observe(tick,tick,a[2:14],a[14:])
        sample = SimpleNamespace(rpy=f[None,3:6], world_velocity=f[None,6:9].astype(np.float32),
                                 omega=f[None,9:12],rot=Rotation.from_euler("xyz",f[None,3:6]).inv(),
                                 loads=f[None,12:16],q=f[None,16:28].astype(np.float32),
                                 dq=f[None,28:40],feet=f[40:].reshape(1,4,3))
        ctl.target(tick,sample,f[:3],target[26:38],bool(target[1]),phase)
    return ctl.export()


def _outputs(out):
    hashes = {}
    for key in REPLAY_KEYS:
        data = np.ascontiguousarray(out[key])
        require(np.isfinite(data).all(),"nonfinite "+key)
        hashes[key] = sha256(data.tobytes()).hexdigest()
    options = out["rl_options"]
    return dict(sha256=hashes, ticks=len(out["robust_targets"]), early=int(out["rl_early"].sum()),
                options=np.bincount(options[:,1].astype(int),minlength=7).tolist(),
                peak_rad=float(abs(out["robust_targets"][:,14:26]).max()))


def _match_capture(replayed,z):
    delta = {}
    for key in REPLAY_KEYS:
        recorded = z[key]
        actual = replayed[key]
        require(recorded.shape == actual.shape and np.isfinite(actual).all()
                and np.isfinite(recorded).all(),"incomplete recorded output")
        if key in ("rl_index","rl_early","rl_sensors"):
            require(np.array_equal(actual,recorded),"different option or acquisition clock")
        else:
            np.testing.assert_allclose(actual,recorded,atol=1.e-10,rtol=0.,equal_nan=False)
            delta[key] = float(np.max(abs(actual-recorded)))
    return delta


def _cpu(request):
    require(sys.flags.isolated and os.environ.get("CUDA_VISIBLE_DEVICES")==""
            and Path.cwd() not in (ROOT,Path(request["root"])),"expected isolated CPU replay")
    require(request["code"]==_source_files(),"different CPU source")
    block._pin(STAND,judge.STAND)
    with np.load(STAND,allow_pickle=False) as ref:
        feet = ref["feet"]
    summary = {}
    for group,record in request["examples"].items():
        path = Path(request["root"])/record["file"]
        block._pin(path,record["sha256"])
        group_result = {}
        with np.load(path,allow_pickle=False) as z:
            for tag,weight in request["weights"].items():
                candidate = Path(weight["path"])
                require(candidate.is_absolute() and candidate.resolve()==candidate
                        and candidate.stem==tag,"non-local binding")
                block._pin(candidate,weight["sha256"])
                spec = bind(candidate,weight["sha256"],weight["seed"])
                results = _replay(spec,z,feet)
                require(results["rl_updates"]==weight["generation"] and
                        results["rl_checkpoint"]==weight["sha256"],"wrong loaded policy")
                info = _outputs(results)
                if tag == PARENT:
                    info["captured_max_abs"] = _match_capture(results,z)
                group_result[tag] = info
        summary[group] = group_result
    return summary


def _isolated(root,weights,examples,code,copy=None):
    # -I ignores the caller's working directory, environment and user site.
    # Add only the selected checkout and the interpreter's numerical packages.
    roots = list(dict.fromkeys(str(p) for p in
                 (ROOT,SIM,ROOT/PATHS["protocol_source"],Path(np.__file__).parent.parent,
                  Path(scipy.__file__).parent.parent)))
    start = ("import json,sys; sys.path[:0]=json.loads(sys.argv[1]); "
             "from workbench.research.analysis.go2_gen2_deadline_handoff import _cpu; "
             "print(json.dumps(_cpu(json.load(sys.stdin)),allow_nan=False))")
    rows = {}
    for tag,weight in weights.items():
        path = root/weight["source"] if copy is None else copy/weight["copy"]
        require(path.resolve()==path and path.stem==tag,"indirect weight path")
        require(copy is None or not path.samefile(root/weight["source"]),"checkpoint is not a copy")
        rows[tag] = dict(weight,path=str(path))
    data = dict(root=str(root),examples=examples,code=code,weights=rows)
    env = dict(os.environ,CUDA_VISIBLE_DEVICES="",OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",
               MKL_NUM_THREADS="1",NUMEXPR_NUM_THREADS="1")
    with TemporaryDirectory(prefix="gen2-readback-") as tmp:
        result = subprocess.run([sys.executable,"-IB","-c",start,json.dumps(roots)],cwd=tmp,
                                input=json.dumps(data),env=env,text=True,stdout=subprocess.PIPE,check=True)
    return json.loads(result.stdout)


def _document(data):
    rows = []
    names = {"research_baseline":"연구 기준", "dr_child":"무작위 학습", "nominal_control":"명목 대조"}
    for tag,row in sorted(data["weights"].items(),key=lambda item:(item[1]["generation"],item[0])):
        rows.append(f"| `{tag}` | {names[row['role']]} | {row['generation']} | `{row['sha256']}` |")
    public = data["public"]
    fail = public["restart"]["first_violation"]
    require(public["pulse"]["passed"] and not public["restart"]["passed"] and fail
            and fail["reason"]=="home100" and fail["tick"]==285,"different public outcome")
    lines = [
        "# Go2 2세대 보행 연구 중간 인계",
        "",
        "두 시드의 v10을 연구 기준으로 보존했다. v16 네 개는 같은 시드의 무작위 v10에서 각각 "
        "6회 갱신한 연구용 후보와 대조군이다. 분기당 76,800틱을 사용했다. 선별과 승격을 하지 않았다.",
        "",
        "| 파일 이름 | 용도 | 누적 갱신 | SHA-256 |","|---|---|---:|---|",*rows,"",
        "## CPU에서 다시 확인하기","",
        "저장소 루트에서 설치된 개발 환경의 Python으로 실행한다. G는 회수한 공개 증거 폴더, "
        "OUT은 이 안내가 있는 폴더다. 저장소와 증거를 옮겼다면 새 절대 경로를 쓴다.",
        "",
        "```bash",
        'G="$PWD/workbench/evidence/generated/go2-gen2-1222g1/inc235/bound320"',
        'OUT="/absolute/path/to/handoff"',
        'python3 -B -m workbench.research.analysis.go2_gen2_deadline_handoff "$G" "$OUT" --verify',
        "```","",
        "새 경량 인계본을 만들 때만 마지막 `--verify`를 빼고 새 출력 경로를 준다. "
        "검증은 기존 폴더를 변경하지 않는다. `weights/`에는 6개 NPZ만 둔다. "
        "저장소의 검증 코드와 G의 원본·영수증을 별도로 보존한다. "
        "manifest.json의 cpu에 기록된 Python·NumPy·SciPy를 사용한다. "
        "수치 환경이 달라지면 출력의 바이트 지문이 바뀔 수 있다.",
        "",
        "## 확인 범위","",
        f"- 시드 226102의 공개 WQ pulse {public['pulse']['ticks']}틱은 통과했다. "
        f"WQ restart {public['restart']['ticks']}틱에서는 285틱에 중간 정지 home100 기준을 처음 놓쳤다. "
        "두 판정은 기존 v10 물리 기록을 다시 채점한 결과다.",
        "- v10은 시드별 기준으로 고정했다. 새로 갱신한 두 행은 steer와 translate이다. "
        "역방향 명령 직후의 조기 보정은 같은 시드 v10 translate 행을 기준으로 삼는다. "
        "관측은 코드의 고정 식으로 정규화하고 −1에서 1로 제한한다. 별도 통계 파일은 없다.",
        "- 원본과 복사본은 서로 다른 빈 작업 경로에서 CPU 프로세스를 새로 시작해 절대 경로를 다시 지정한다. "
        "탐색은 끈다. 기록된 몸체·팔 센서, 제어 단계, 보정 전 목표를 그대로 입력해 "
        "30개 관측의 정규화와 7개 채널의 결정, 12관절 보정값 및 목표까지 비교한다. "
        "원본과 복사본의 배열 해시는 모두 일치해야 한다.",
        "- 두 궤적을 실제로 생성한 dr226102-v10에만 기록과의 추가 대조를 적용한다. "
        "옵션 인덱스·조기 개입·센서 시계는 정확히 일치하고, 실수 출력 허용 오차는 절대 1e-10이다. "
        "다른 가중치의 출력은 같은 관측을 입력했을 때의 결과다. 각 후보로 다시 걸었을 때의 성적은 미확인이다.",
        "- `manifest.json`의 weights와 lineage에 원본 경로, 시드, 선조와 갱신별 증거가 있다. "
        "public에 대표 원본과 최초 실패, replay에 출력 지문, controller에 PD·제한·보호 설정, "
        "dependencies에 물리 실행의 외부 자료 위치와 지문을 기록했다. 경로는 archive 또는 저장소 기준이다. "
        "archived_driver와 overlay는 수집 당시 실행기의 보존 위치다. 보존 폴더의 코드는 실행하지 않는다.",
        "",
        "## 전체 물리 재현에 필요한 별도 자료","",
        "공개 screen9942의 manifest 두 개에서 inputs 전체와 engine.json을 대조한다. "
        "서버 원형 turn965control에 공개 worker가 덮인 실행 구성이며, 정확한 Sim 이미지·"
        "네이티브 모듈과 패치·프로토콜·모델·카메라 보정·설정·연구 소스·기립 기준·CTS를 모두 확인해야 한다. "
        "external_or_changed는 이 저장소 및 등록된 worker로 일치 확인하지 못한 항목이다. "
        "서버 경로는 수집 당시 경로이며 현재 가용성은 확인하지 않았다.",
        "",
        "걷기 목표는 CTS와 940 제동, 961·965 지지 보정에 의존한다. 이 파일로 CTS나 고정 제어기를 "
        "다시 실행하지 않았다. 10 ms 물리 주기와 하위 4단계, 50 Hz 보정과 100 Hz 출력을 "
        "유지한 전물리 재현 및 최종 모터 재실행은 별도 검증 대상이다. "
        "UI 탑재·Robot·실기용 실행 권한과 보행 안전 판정은 제공하지 않는다.",
    ]
    return "\n".join(lines)+"\n"


def _inventory(folder,weights):
    expected = {"README.md","manifest.json","SHA256SUMS","weights",*(w["copy"] for w in weights.values())}
    actual = {str(f.relative_to(folder)) for f in folder.rglob("*")}
    require(actual==expected and all(not (folder/p).is_symlink() for p in expected),
            "unexpected or indirect handoff content")
    for row in weights.values():
        block._pin(folder/row["copy"],row["sha256"])


def _checks(folder,weights):
    names = sorted(["README.md","manifest.json",*(w["copy"] for w in weights.values())])
    return "".join(f"{block._pin(folder/name)}  {name}\n" for name in names)


def _save(folder,data):
    (folder/"manifest.json").write_text(json.dumps(data,ensure_ascii=False,sort_keys=True,
                                                   indent=2,allow_nan=False)+"\n")
    (folder/"README.md").write_text(_document(data))
    (folder/"SHA256SUMS").write_text(_checks(folder,data["weights"]))


def _verify(folder,data):
    _inventory(folder,data["weights"])
    require((folder/"SHA256SUMS").read_text()==_checks(folder,data["weights"]),"bad handoff checksums")
    saved = block._read(folder/"manifest.json")
    require(saved==data and (folder/"README.md").read_text()==_document(data),
            "handoff does not reproduce on this checkout or numerical stack")


def handoff(root,out,*,verify=False):
    root = Path(root).resolve(strict=True)
    out = Path(out).absolute()
    require(out.resolve()==out and out!=root,"use a separate direct output folder")
    if verify:
        require(out.is_dir(),"missing handoff")
    elif out.exists():
        raise FileExistsError(out)
    weights,lineage = _lineage(root)
    examples,inputs,stand = _protocol(root)
    code = _source_files()
    meta = dict(schema=1, study_only=True, promote=False, selected=None, engine_launched=False,
                physical_reproduction=False, real_robot=False, ui=False, checkpoint_status="research_only",
                archive=str(Path("workbench/evidence/generated/go2-gen2-1222g1/inc235/bound320")),
                parent_registry=PAIR, audit=dict(file=AUDIT,sha256=BLOCK), screen_review=SCREEN,
                weights=weights, lineage=lineage, public=examples, controller=_settings(stand),
                dependencies=_external(root,inputs), replay_code=code,
                cpu=dict(python=sys.version.split()[0],numpy=np.__version__,scipy=scipy.__version__),
                replay=_isolated(root,weights,examples,code))
    if not verify:
        out.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(prefix=".go2-handoff-",dir=None if verify else out.parent) as temp:
        folder = out if verify else Path(temp).resolve()
        if verify:
            _inventory(folder,weights)
        else:
            (folder/"weights").mkdir()
            for item in weights.values():
                with (folder/item["copy"]).open("xb") as file:
                    file.write((root/item["source"]).read_bytes())
        copied = _isolated(root,weights,examples,code,folder)
        require(copied==meta["replay"],"isolated CPU outputs do not match")
        meta["independent_rebind_equal"] = True
        if not verify:
            _save(folder,meta)
        _verify(folder,meta)
        if not verify:
            # Publish only after both reads. Never replace existing evidence.
            out.mkdir()
            for child in folder.iterdir():
                child.rename(out/child.name)
    return meta


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("archive",type=Path)
    parser.add_argument("out",type=Path)
    parser.add_argument("--verify",action="store_true",help="reconstruct without modifying the handoff")
    args = parser.parse_args()
    data = handoff(args.archive,args.out,verify=args.verify)
    print(json.dumps(dict(checkpoints=len(data["weights"]),updates=len(data["lineage"]),
                          isolated_equal=data["independent_rebind_equal"],engine_launched=False,
                          promote=False,manifest_sha256=block._pin(args.out/"manifest.json"))))


if __name__=="__main__":
    main()

