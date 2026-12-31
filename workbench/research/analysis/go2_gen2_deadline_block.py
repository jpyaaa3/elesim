"""Read-only CPU reconstruction of the first public Gen2 deadline block.

Only the twelve named kits are in scope. Server paths identify archived
files under one local root. Never execute copied workers, open a sealed set,
write a policy, or launch a simulator.
"""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re

import numpy as np

from . import go2_gen2_deadline_audit as standalone
from . import go2_gen2_mixed_terrain as mixed
from .go2_gen2_surface import exposure
from .go2_robust_acceptance_registry import digest as compact, require
from ..experiments import go2_gen2_deadline_split as split
from ..experiments.go2_gen2_deadline import ACTIVE, FROZEN
from ..experiments.go2_gen2_deadline_contract import SEEDS, UPDATES, V10, validate_batch
from ..experiments.go2_gen2_deadline_training_worker import verify_arm_prefix
from ..support.go2_gen2_stage_two_dispatch import GPUS, IMAGE


SERVER = Path("/home/hckang/ws/newsim/diagnostics")
CORES = {"996":"2f46f7d850b34d5cdddd12c03c8a8a85a5875fe25a49b02d7260e424af9c219b",
         "997":"cb3909a54a78571e30a44fcbbe946686c0304456b1bcf1ff55b2929ad465803f"}
REUSED = "fit9901u0-nom226101-all"
FIRST_CONTRACT = "16f2d6382c6f52b30e5db5dfd7995e30511e75d5811ce1cbbee49e623ac8ded3"
ENGINE = "5ab8fcd196b83ff89b84fdc62349d4d656442f8ea986aa57858658e2c1b0d03e"
AXES = ("linear_mm","roll_deg","bend1_deg","bend2_deg")


def _read(path):
    return json.loads(path.read_bytes())


def _local(root,name,base=None):
    path = Path(name)
    require(".." not in path.parts and bool(path.name), "invalid archive path")
    if path.is_absolute():
        rel = path.relative_to(SERVER)
        require(len(rel.parts)>1 and rel.parts[0] in ("go2-gen2-v2","go2-gen2-v2-field413"),
                "foreign archive root")
        path = root.joinpath(*rel.parts[1:])
    else:
        require(base is not None,"expected absolute server path")
        path = base/path
    require(path.is_relative_to(root) and path.resolve()==path,"indirect archive path")
    return path


def _pin(path,expected=None):
    require(not path.is_symlink(),f"indirect file {path.name}")
    value = sha256(path.read_bytes()).hexdigest()
    require(expected is None or value==expected,f"changed digest {path}")
    return value


def _marks(root,path,expected=None):
    _pin(path,expected)
    seen = {}
    for line in path.read_text().splitlines():
        hexcode,name = line.split("  ",1)
        require(re.fullmatch("[0-9a-f]{64}",hexcode) is not None,"invalid manifest digest")
        member = _local(root,name,path.parent)
        require(seen.get(member,hexcode)==hexcode,"conflicting signatures")
        seen[member] = _pin(member,hexcode)
    require(seen,"empty signed manifest")
    return seen


def _kit_name(seed,u):
    return f"v2-fit{997 if u==5 else 996}{seed-226100}u{u}"


def _context(root,seed,u):
    name = _kit_name(seed,u)
    kit = root/name
    task = root/"v2-deadline968"/name
    state = _read(task/"result.json")
    require(state["state"]=="verified" and state["code"]==0,"unverified scheduled job "+name)
    _pin(task/"job.json",state["request"])
    job = _read(task/"job.json")
    files = _marks(root,kit/"files.sha256",job["pin"])
    require(kit/"registration.json" in files,"missing registration signature")
    config = _read(kit/"registration.json")
    version = "997" if u==5 else "996"
    core = root/("v2-physical"+version)
    require(config["seed"]==seed and config["update"]==u and config["stem"]==name[3:]
            and config["core"]==core.name and config["source"]==CORES[version]
            and config["previous"]==(_kit_name(seed,u-1) if u else "")
            and job["kit"]==name and config["board"]==job["gpu"]==GPUS[job["uuid"]]
            and config["allowed"]==job["trials"],"wrong scheduled study or predecessor")
    stage = _marks(root,core/"stage.sha256",CORES[version])
    require(core/"bundle.json" in stage,"unsigned study bundle")
    bundle = _read(core/"bundle.json")
    review = _marks(root,kit/"review.ok",state["review"])
    require(kit/"preflight.ok" in review and kit/"paired.json" in review,"missing paired signature")
    checks = _marks(root,kit/"preflight.ok")
    require({kit/"files.sha256",kit/"modules.json",kit/"bindings.json",core/"stage.sha256"}<=checks.keys(),
            "missing preflight signature")
    modules = _read(kit/"modules.json")
    paired = _read(kit/"paired.json")
    bindings = _read(kit/"bindings.json")
    require(bundle["parents"]["dr"+str(seed)]==V10[seed] and bundle["mixed"] and not bundle["promote"]
            and bundle["modules"].items()<=modules.items()
            and paired["seed"]==seed and paired["update"]==u
            and paired["study_only"] is True and paired["promote"] is False
            and set(paired["actors"])==set(bindings)=={f"dr{seed}",f"nom{seed}"},
            "different paired policy or controller")
    return dict(kit=kit,job=job,core=core,stage=stage,bundle=bundle,config=config,modules=modules,
                review=review,checks=checks,actors=paired["actors"],bindings=bindings,state=state)


def _capture(root,ctx,trial,tag,parent):
    kit = ctx["kit"]
    auth_dir = kit
    copied = trial==REUSED
    if copied:
        require(kit.name=="v2-fit9961u0" and ctx["config"].get("reuse_nominal")=="v2-fit9901u0"
                and tag=="nom226101","unregistered trial reuse")
        auth_dir = root/"v2-fit9901u0"
    else:
        require(trial in ctx["config"]["allowed"] and trial.startswith(ctx["config"]["stem"]+"-"+tag+"-"),
                "unregistered physical trial")
    mark = kit/(trial+".capture.ok")
    require(mark in ctx["review"],"missing capture signature")
    captures = _marks(root,mark)
    folder = root/("jobs-"+trial)/"optimized"
    td = folder/"work/trials"
    plan = root/trial/"plans/d2.json"
    auth = auth_dir/(trial+".auth.json")
    require(set(captures)=={folder/"manifest.json",td/"receipt.json",td/"effective.json",
                            td/"engine.json",plan,auth},"different capture inventory")
    manifest = _read(folder/"manifest.json")
    approval = _read(auth)
    inputs,executor = manifest["inputs"],manifest["executor"]
    material = {k:v for k,v in inputs.items() if k not in ("cases","parent")}
    require(manifest["complete"] is True and manifest["accepted"] is True
            and executor["gpu_uuid"]==approval["gpu_uuid"]==ctx["job"]["uuid"]
            and approval["image"]==executor["roles"]["sim"]["image_id"]==IMAGE
            and approval["branch"]==tag and approval["screen"]=="supportempty03"
            and compact([material,approval["gpu_uuid"],IMAGE])==approval["screen_bundle"]
            and approval["parent"]==inputs["parent"]["."]["sha256"]==parent
            and inputs["cases"]["."]["sha256"]==approval["cases"]==captures[plan]
            and captures[td/"engine.json"]==ENGINE,"inconsistent physical identity "+trial)
    # Only u0 nominal 226101 came from the recorded 990 capture. Verify its
    # original worker pin and independently replay it against the 996 plan.
    for name,value in ctx["modules"].items():
        expected = FIRST_CONTRACT if copied and name=="go2_gen2_deadline_contract.py" else value
        require(inputs["research"][name]["sha256"]==expected,"unexpected physical module "+name)
    artifacts = manifest["artifacts"]
    receipt = _read(td/"receipt.json")
    require(receipt["accepted"] is True and receipt["files"],"unaccepted capture")
    for name,value in receipt["files"].items():
        require(Path(name).name==name and artifacts["work/trials/results/"+name]["sha256"]==value,
                "inconsistent physical receipt")
    for key,meta in artifacts.items():
        if key.startswith("work/trials/"):
            path = _local(root,key,folder)
            _pin(path,meta["sha256"])
            require(path.stat().st_size==meta["bytes"],"wrong captured length")
    require(artifacts["work/trials/parent.npz"]["sha256"]==parent
            and all(artifacts["work/trials/"+key]["sha256"]==captures[td/key]
                    for key in ("engine.json","effective.json","receipt.json")),"missing native provenance")
    return td


def _arm(case,z,ticks):
    result = verify_arm_prefix(case,z,ticks)
    actual = z["arm_measured"]
    axes = np.column_stack((actual[:,:2],actual[:,2:7].sum(1),actual[:,7:].sum(1)))
    units = np.array([1000.,180/np.pi,180/np.pi,180/np.pi])
    target = z["arm_target"]
    moving = np.ptp(case["gen2_probe"]["q"],axis=0)>1.e-8
    # Difference individual encoder readings first, as in verify_arm_prefix.
    # Summing float32 bends before differencing can erase a small motion.
    delta = np.diff(actual,axis=0)
    delta = np.column_stack((delta[:,:2],delta[:,2:7].sum(1),delta[:,7:].sum(1)))
    signed = delta*np.diff(target,axis=0)>0.
    together = signed[:,moving].all(axis=1)
    require(moving.any() and signed.sum(axis=0).tolist()==result["following_ticks"],
            "incorrect arm evidence")
    report = case["gen2_carry"]["expected"]
    return dict(result,mode=report["mode"],kg=report["payload"]["mass_kg"],
                commanded=moving.tolist(),measured_span=(np.ptp(axes,axis=0)*units).tolist(),
                measured_peak_speed=(abs(delta).max(axis=0,initial=0.)*units*100.).tolist(),
                target_span=(np.ptp(target,axis=0)*units*[1,1,5,5]).tolist(),
                simultaneous=int(together.sum()),braking=int(together[case["n"]-1:].sum()),
                linear_reversed=bool((signed[:,0] & (np.diff(target[:,0])>0)).any()
                                     and (signed[:,0] & (np.diff(target[:,0])<0)).any()))


def _pulse(z,case):
    measured = mixed.impact(z,case)
    event, = case["gen2_impacts"]["events"]
    report = measured["reports"]
    require(len(report)<=1,"different pulse count")
    amount = float(np.linalg.norm(report[0]["applied"][:3])) if report else 0.
    raw = z["g2_applied"]
    peak = float(np.linalg.norm(raw[:,1:,:3],axis=2).max()) if raw.size else 0.
    return dict(delivered=measured["exposed"],recovery_observed=measured["recovery_observed"],
                region=event["region"],link=event["link"],start=event["start"],
                target_ns=event["impulse_ns"],measured_ns=amount,peak_n=peak)


def _sample(path,receipt,update):
    with np.load(path,allow_pickle=False) as z:
        case = json.loads(str(z["case"]))
        n = len(z["write"])
        rows = z["rows"]
        options = z["rl_options"]
        early = z["rl_early"]
        require(case["name"]==receipt["name"] and n==receipt["steps"]==len(rows)-1
                and case["deadline_update"]==update and np.array_equal(rows[:,0],np.arange(n+1))
                and len(options)==len(early)==receipt["options"] and str(z["fault"])==receipt["fault"]
                and str(z["rl_checkpoint"])==case["train_parent"]["sha256"]
                and int(z["rl_updates"])==10+update,"sample metadata mismatch")
        item = dict(name=case["name"],key=case["key"],scene=case["scene"],steps=n,
                    pair=case["pair_index"],sign=case["robust"]["sign"],
                    primary=case["pair_index"]<UPDATES[update].pairs,early=int(early.sum()),
                    channels=[int(np.count_nonzero(options[:,1]==k)) for k in ACTIVE],
                    fault=receipt["fault"],budget_cut=receipt["budget_cut"],reward=receipt["reward"],
                    sha256=receipt["sha256"],horizon=case["n"]+case["tail"],release=case["n"],
                    roll_deg=float(abs(rows[:,4]).max()),pitch_deg=float(abs(rows[:,5]).max()))
        if "gen2_carry" in case:
            item["arm"] = _arm(case,z,n)
        if "gen2_surface" in case:
            data = exposure(z,case)
            ticks = {key:sum(f[key] for f in data["feet"].values())
                     for key in ("active_before_ticks","active_after_ticks")} if data["boundary"] else {}
            item["floor"] = dict(boundary=data["boundary"],reached=data["reached"],
                                 feet=data["transitioned_feet"],**ticks)
        if "gen2_impacts" in case:
            item["force"] = _pulse(z,case)
        if "gen2_terrain" in case:
            data = mixed.audit(z,case)
            item["terrain"] = {k:data[k] for k in ("kind","exposed","loaded_ticks","flat_after_release")}
        return item


def _statistics(rows,stats,budget):
    stats = np.asarray(stats,dtype=float)
    require(stats.shape==(7,4) and np.isfinite(stats).all() and not stats[list(FROZEN)].any(),
            "nonfinite or frozen update channel")
    counts = np.sum([r["channels"] for r in rows],axis=0)
    kl = stats[list(ACTIVE),3]
    require(np.array_equal(counts,stats[list(ACTIVE),0]) and (counts>0).all()
            and np.all((kl>=0.) & (kl<=.0242+1.e-10)), "wrong channel count or excessive KL")
    steps = sum(r["steps"] for r in rows)
    require(steps==budget,"different physical cost")
    reserve = [r for r in rows if not r["primary"]]
    cuts = [r for r in rows if r["budget_cut"]]
    require(len(cuts)<=1 and (not cuts or cuts[0] is rows[-1])
            and all(r["budget_cut"]==(not r["fault"] and r["steps"]<r["horizon"]) for r in rows)
            and sum(r["steps"] for r in reserve)==sum(r["horizon"]-r["steps"]
                    for r in rows if r["primary"]), "miscounted reserve or truncation")
    return dict(steps=steps,runs=len(rows),early=sum(r["early"] for r in rows),
                early_runs=sum(bool(r["early"]) for r in rows),channels=counts.tolist(),kl=kl.tolist(),
                faults=dict(Counter(r["fault"] for r in rows if r["fault"])),
                reserve=len(reserve),reserve_ticks=sum(r["steps"] for r in reserve),cuts=len(cuts),
                reward_per_1000=sum(r["reward"] for r in rows)*1000/steps,
                peak_roll_deg=max(r["roll_deg"] for r in rows),peak_pitch_deg=max(r["pitch_deg"] for r in rows))


def _replay(kit,tag,plan,parent,folders,binding,review,child):
    """Rebuild the complete CPU update with the original unsigned design.

    A standalone job records its own credit vectors and statistics ledger.
    A split job recombines all its physical fragments, including reserves.
    """
    log = kit/(tag+".replay.json")
    require(log in review and child in review,"unsigned replay or descendant")
    saved = _read(log)
    if binding["split"]:
        output = kit/("update-"+tag)
        require({output/"receipt.json",output/(tag+".json")}<=review.keys(),"missing aggregate signature")
        replay = split.replay(_read(plan),parent,folders,output)
        expected = dict(saved)
        actual = dict(replay)
        first = expected.pop("statistics")
        second = actual.pop("statistics")
        require(child==output/saved["child"] and expected==actual,"different split ledger")
        stats,rows = first,saved["trajectories"]
    else:
        folder, = folders
        replay = standalone.replay(folder,plan,parent)
        expected = dict(saved)
        actual = dict(replay)
        first = expected.pop("kl")
        second = actual.pop("kl")
        require(child.parent==folder/"results" and expected==actual,"different standalone replay")
        ledger, = _read(folder/"results"/(tag+".json"))
        stats,rows = ledger["statistics"],ledger["trajectories"]
    np.testing.assert_allclose(first,second,rtol=2.e-10,atol=2.e-10)
    require(saved["update_reproduced"] is True and saved["branch"]==tag
            and saved["plan_sha256"]==binding["schedule"] and saved["steps"]==binding["planned"]
            and saved.get("before",saved.get("from_sha256"))==binding["pin"]
            and saved.get("after",saved.get("to_sha256"))==review[child], "wrong replay identity")
    return stats,rows,saved


def _branch(root,ctx,seed,index,tag,previous):
    kit = ctx["kit"]
    binding = ctx["bindings"][tag]
    actor = ctx["actors"][tag]
    step = UPDATES[index]
    parent = _local(root,binding["parent"])
    child = _local(root,actor["path"])
    design = kit/(tag+".json")
    event = tag+f"-u{index}.json"
    pre = ctx["core"]/"plans"/event
    signed = ctx["bundle"]["events"][event]
    require((parent,binding["pin"])==previous and ctx["checks"][parent]==actor["parent"]==previous[1]
            and actor["pin"]==ctx["review"][child] and child.name==f"{tag}-v{index+11}.npz"
            and ctx["checks"][design]==binding["schedule"] and ctx["stage"][pre]==signed["pin"]
            and signed["steps"]==actor["steps"]==binding["planned"]==step.budget
            and signed["pairs"]==step.pairs and signed["split"]==binding["split"],
            "broken predecessor or wrong schedule "+tag)
    registered = _read(pre)
    if index:
        for row in registered:
            require("sha256" not in row["train_parent"],"prebound descendant")
            row["train_parent"]["sha256"] = previous[1]
    require(registered==_read(design),"different paired design")
    validate_batch(registered)
    first = registered[0]
    require(first["branch"]==tag and first["seed"]==seed and first["deadline_update"]==index,
            "wrong signed branch")
    trials = actor["trials"]
    require(len(trials)==len(set(trials)) and trials,"missing or duplicate trial")
    folders = [_capture(root,ctx,t,tag,actor["parent"]) for t in trials]
    stats,records,saved = _replay(kit,tag,design,parent,folders,binding,ctx["review"],child)
    locations = {}
    for folder in folders:
        for name in _read(folder/"receipt.json")["files"]:
            if name.endswith(".npz") and not name.endswith(".credit.npz") and name!=child.name:
                require(name not in locations,"duplicate signed rollout")
                locations[name] = folder/"results"/name
    require(len(records)==len(locations) and saved["generation"]==index+11,
            "changed trajectory inventory")
    rows = [_sample(locations[r["name"]+".npz"],r,index) for r in records]
    require([(r["pair"],r["sign"]) for r in rows if r["primary"]]==
            [(j,s) for j in range(step.pairs) for s in (1,-1)],"missing signed primary")
    summary = _statistics(rows,stats,step.budget)
    return dict(summary,seed=seed,branch=tag,update=index,stratum=step.name,
                parent=actor["parent"],child=actor["pin"],plan=binding["schedule"],
                review=ctx["state"]["review"],replay=ctx["review"][kit/(tag+".replay.json")],
                generation=saved["generation"],split=binding["split"],trials=trials,
                statistics=stats,episodes=rows), (child,actor["pin"])


def _exposures(results):
    rows = [r for item in results for r in item["episodes"]]
    arms = []
    for key in ("G","H"):
        for size in (1,2,3,4):
            selected = [r["arm"] for r in rows if "arm" in r and r["arm"]["mode"]==key
                        and sum(r["arm"]["commanded"])==size]
            if not selected:
                continue
            spans = np.asarray([x["measured_span"] for x in selected])
            arms.append(dict(mode=key,axes=size,count=len(selected),mass_kg=sorted({r["kg"] for r in selected}),
                complete=sum(r["complete_motion"] for r in selected),
                simultaneous=sum(r["simultaneous"]>0 for r in selected),
                braking=sum(r["braking"]>0 for r in selected),braking_ticks=sum(r["braking"] for r in selected),
                linear_reversed=sum(r["linear_reversed"] for r in selected),
                following_ticks=np.sum([x["following_ticks"] for x in selected],axis=0).tolist(),
                median_span=np.median(spans,axis=0).tolist(),maximum_span=np.max(spans,axis=0).tolist(),
                peak_speed=np.max([r["measured_peak_speed"] for r in selected],axis=0).tolist(),
                worst_tracking_ratio=max(r["tracking_ratio"] for r in selected)))
    forces = [r["force"] for r in rows if "force" in r]
    full = [r for r in forces if r["delivered"]]
    floors = [r["floor"] for r in rows if "floor" in r]
    boundaries = [r for r in floors if r["boundary"]]
    terrain = [r["terrain"] for r in rows if "terrain" in r]
    return dict(axes=AXES,arm=arms,
                force=dict(requested=len(forces),complete=len(full),
                           recovery_observed=sum(x["recovery_observed"] for x in full),
                           regions=dict(Counter(x["region"] for x in full)),
                           max_ns=max((x["measured_ns"] for x in full),default=None),
                           peak_n=max((x["peak_n"] for x in full),default=None)),
                floor=dict(total=len(floors),reached=sum(bool(x["reached"]) for x in floors),
                           boundaries=len(boundaries),crossed=sum(bool(x["reached"]) for x in boundaries)),
                terrain={key:dict(count=sum(x["kind"]==key for x in terrain),
                             reached=sum(x["kind"]==key and bool(x["exposed"]) for x in terrain))
                         for key in sorted({x["kind"] for x in terrain})})


def report(root,*,partial=False):
    root = Path(root).resolve(strict=True)
    results,missing = [],[]
    for seed in SEEDS:
        original = root/f"jobs-brake780-dr{seed}/optimized/work/trials/results/dr{seed}-v10.npz"
        actors = {tag+str(seed):(original,V10[seed]) for tag in ("dr","nom")}
        for index in range(len(UPDATES)):
            try:
                ctx = _context(root,seed,index)
                pair = [_branch(root,ctx,seed,index,tag,parent) for tag,parent in actors.items()]
            except FileNotFoundError as exc:
                if not partial:
                    raise
                filename = Path(exc.filename).relative_to(root)
                missing.append(dict(seed=seed,from_update=index,missing=str(filename)))
                break
            results.extend(item for item,_ in pair)
            actors = {item["branch"]:child for item,child in pair}
    totals = {}
    for seed in SEEDS:
        for tag in ("dr","nom"):
            branch = tag+str(seed)
            items = [x for x in results if x["branch"]==branch]
            episode_keys = ("steps","runs","early","early_runs","reserve","reserve_ticks","cuts")
            totals[branch] = dict({field:sum(r[field] for r in items) for field in episode_keys},
                updates=len(items),faults=sum(sum(r["faults"].values()) for r in items),
                channels=[sum(r["channels"][i] for r in items) for i in range(2)],
                max_kl=max((max(r["kl"]) for r in items),default=None))
    ticks = sum(r["steps"] for r in results)
    complete = not missing
    require(not complete or (len(results)==24 and ticks==307200 and
            all(t["steps"]==76800 for t in totals.values())),"incomplete block")
    composition = []
    for branch in results:
        if branch["update"] not in (2,3,5) or not branch["branch"].startswith("dr"):
            continue
        originals = [x for x in branch["episodes"] if x["primary"] and "arm" in x]
        groups = {}
        for item in originals:
            groups.setdefault(item["pair"],[]).append(item["arm"])
        if groups:
            sizes = Counter(sum(pair[0]["commanded"]) for pair in groups.values())
            require(all(len(pair)==2 and pair[0]["commanded"]==pair[1]["commanded"]
                        for pair in groups.values()),"different active axes between signs")
            composition.append(dict(seed=branch["seed"],update=branch["update"],pairs=len(groups),
                single=sizes[1],partial=sizes[2]+sizes[3],four=sizes[4],
                both_followed=sum(all(r["simultaneous"]>0 for r in pair) for pair in groups.values()),
                both_braking=sum(all(r["braking"]>0 for r in pair) for pair in groups.values())))
    return dict(complete=complete,missing=missing,ticks=ticks,updates=len(results),totals=totals,
                composition=composition,
                results=results,primary=_exposures([{**r,"episodes":[x for x in r["episodes"]
                    if x["primary"]]} for r in results]),all_executed=_exposures(results),
                solver_launched=False,training_only=True,promote=False)


def markdown(data):
    """Keep signed acquisition counts separate from independent validation."""
    status = "전량 검산" if data["complete"] else "부분 검산"
    lines = ["# Go2 2세대 첫 학습 블록 "+status,"",
             f"저장된 갱신 {data['updates']}/24개를 CPU에서 재계산했다. "
             f"검산된 물리 예산은 {data['ticks']:,}/307,200틱이다. "
             "시드별로 무작위와 명목 양쪽이 확인된 연속 구간만 집계했다.",
             "", "학습 중 관측과 가중치 재현을 확인하는 표다. 미사용 환경의 보행 성적은 따로 검증한다."]
    if data["missing"]:
        lines += ["","## 미회수 자료",""]
        for gap in data["missing"]:
            lines.append(f"- 시드 {gap['seed']}에서 u{gap['from_update']} 이후를 제외했다. "
                         f"먼저 확인할 파일은 `{gap['missing']}`이다.")
    lines += ["","## 시드별 학습량","",
              "| 분기 | 갱신 | 틱 | 실행 | 조기 보정 | 조향 / 이동 | 최대 KL | 보호 종료 | 예비 틱 | 예산 절단 |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for tag,t in data["totals"].items():
        kl = "–" if t["max_kl"] is None else f"{t['max_kl']:.6f}"
        lines.append(f"| {tag} | {t['updates']} | {t['steps']:,} | {t['runs']} | {t['early']} | "
                     f"{t['channels'][0]} / {t['channels'][1]} | {kl} | {t['faults']} | "
                     f"{t['reserve_ticks']} | {t['cuts']} |")
    lines += ["","dr은 무작위, nom은 명목 분기다. 같은 시드에서는 동일한 v10에서 출발한다. "
              "조기 보정은 반전 직후의 이동 보정 선택 횟수다. 조향·이동은 학습에 반영한 선택 횟수이고 "
              "나머지 5개 채널은 동결했다. 채널별 KL 상한은 0.0242다.",
              "","## 갱신별 검산","",
              "| 분기 | 갱신 | 과제 | 틱 | 보상 / 1,000틱 | 조기 보정 | 조향 / 이동 | KL 조향 / 이동 | 보호 종료 | 예비 실행 / 절단 |",
              "|---|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for row in data["results"]:
        lines.append(f"| {row['branch']} | u{row['update']} → v{row['generation']} | {row['stratum']} | "
                     f"{row['steps']:,} | {row['reward_per_1000']:.2f} | {row['early']} | "
                     f"{row['channels'][0]} / {row['channels'][1]} | "
                     f"{row['kl'][0]:.6f} / {row['kl'][1]:.6f} | {sum(row['faults'].values())} | "
                     f"{row['reserve']} / {row['cuts']} |")
    lines += ["","분기마다 외란이 달라 보상을 정책 우열로 해석할 수 없다. "
              "탐색 잡음의 +·− 부호 쌍은 두 번의 실행으로 센다. 조기 종료로 남은 예산은 등록한 예비 경로로 채운다."]
    if any(REUSED in row["trials"] for row in data["results"]):
        lines += ["","시드 226101 명목 u0는 등록된 fit990 수집 결과를 한 번만 계산했다. "
                  "해당 원본의 승인과 fit996의 명목 일정, 자식 가중치를 대조했다."]
    primary = data["primary"]
    if primary["arm"]:
        lines += ["","## 팔 운동 실측","",
                  "첫 표는 부호 쌍을 한 원형으로 센다. u2·u3의 설계 목표는 시드별 단일축 4개, "
                  "2~3축 4개, 4축 8개다. u5 경계 과제와 별도 공개 회귀를 이 목표에 합산하지 않는다.",
                  "","| 시드 | 갱신 | 원형 | 단일축 | 2~3축 | 4축 | 양쪽 부호 모두 추종 | 양쪽 모두 제동 중첩 |",
                  "|---|---|---:|---:|---:|---:|---:|---:|"]
        for group in data["composition"]:
            lines.append(f"| {group['seed']} | u{group['update']} | {group['pairs']} | "
                         f"{group['single']} | {group['partial']} | {group['four']} | "
                         f"{group['both_followed']} | {group['both_braking']} |")
        lines += ["","다음 표는 예비 실행을 제외하고 u5까지 확인한 모든 본편의 부호별 실행 수다. "
                  "제동 중첩은 정지 요청 틱으로 진입하는 순간부터 명령한 모든 축의 엔코더가 "
                  "같은 틱에 각 명령 방향으로 움직인 실행 수다.",
                  "","| 적재 방식 | 명령 축 | 실행 | 경로 완료 | 동시 운동 | 제동 중첩 | 리니어 반전 | 하중 kg |",
                  "|---|---:|---:|---:|---:|---:|---:|---|"]
        for arm in primary["arm"]:
            masses = ", ".join(f"{v:g}" for v in arm["mass_kg"])
            lines.append(f"| {arm['mode']} | {arm['axes']} | {arm['count']} | {arm['complete']} | "
                         f"{arm['simultaneous']} | {arm['braking']} | {arm['linear_reversed']} | {masses} |")
        lines += ["","| 적재 방식 | 실측 축 | 폭 중앙값 | 최대 폭 | 추종 틱 |",
                  "|---|---|---:|---:|---:|"]
        for arm in primary["arm"]:
            for i,key in enumerate(("리니어 mm","롤 °","굽힘 1 °","굽힘 2 °")):
                lines.append(f"| {arm['mode']} | {key} | {arm['median_span'][i]:.2f} | "
                             f"{arm['maximum_span'][i]:.2f} | {arm['following_ticks'][i]:,} |")
        lines += ["","폭은 실행별 실측 최댓값과 최솟값의 차이다. 굽힘은 구간별 5관절의 합이다. "
                  "고정된 축의 미세 흔들림은 명령한 운동에 넣지 않는다."]
    floor = primary["floor"]
    force = primary["force"]
    lines += ["","## 본편의 외란 노출","",
              f"- 이동 중 바닥 재질을 확인한 실행은 {floor['reached']}/{floor['total']}건이다. "
              f"경계를 건너 같은 발로 두 재질에 하중을 실은 실행은 {floor['crossed']}/{floor['boundaries']}건이다."]
    for key,t in primary["terrain"].items():
        lines.append(f"- {key} 지형 노출은 {t['reached']}/{t['count']}건이다.")
    if force["requested"]:
        lines.append(f"- 외력은 {force['complete']}/{force['requested']}건에서 전체 파형이 확인됐다. "
                     f"가력 후 회복 관찰 구간까지 기록된 실행은 {force['recovery_observed']}건이다.")
    if force["complete"]:
        lines.append(f"- 완전 전달된 파형의 최대 실측 충격량은 {force['max_ns']:.3f} N·s, "
                     f"최대 힘은 {force['peak_n']:.2f} N이다.")
    stops = [e for row in data["results"] for e in row["episodes"]
             if e["fault"] or not e["primary"]]
    if stops:
        lines += ["","## 보호 종료와 예비 실행","",
                  "| 실행 | 명령 | 실측 / 예정 틱 | 종료 사유 | 최대 절대 롤 / 피치 ° |",
                  "|---|---|---:|---|---:|"]
        for e in stops:
            reason = e["fault"] or ("예비 예산 절단" if e["budget_cut"] else "예비 완료")
            lines.append(f"| {e['name']} | {e['key']} | {e['steps']} / {e['horizon']} | {reason} | "
                         f"{e['roll_deg']:.2f} / {e['pitch_deg']:.2f} |")
    return "\n".join(lines)+"\n"


def publish(folder,data):
    folder = Path(folder)
    documents = {"block.json":json.dumps(data,indent=2,sort_keys=True,ensure_ascii=False,allow_nan=False)+"\n",
                 "block.md":markdown(data)}
    folder.mkdir(parents=True,exist_ok=True)
    require(not folder.is_symlink(),"indirect destination")
    for name,content in documents.items():
        dest = folder/name
        require(not dest.is_symlink() and (not dest.exists() or dest.read_bytes()==content.encode()),
                "existing different report "+name)
    for name,content in documents.items():
        dest = folder/name
        if not dest.exists():
            with dest.open("xb") as out:
                out.write(content.encode())


def main():
    cli = ArgumentParser()
    cli.add_argument("root",type=Path)
    cli.add_argument("output",type=Path)
    cli.add_argument("--partial",action="store_true",help="report only a paired verified prefix per seed")
    args = cli.parse_args()
    data = report(args.root,partial=args.partial)
    publish(args.output,data)
    print(json.dumps({k:data[k] for k in ("complete","updates","ticks","missing","totals")}))


if __name__=="__main__":
    main()
