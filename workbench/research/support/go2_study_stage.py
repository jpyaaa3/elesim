"""Rebuild GPU1 development inputs from maintained code and the 1216 registry.

Run from the repository root. The planning model and pinned controller are
historical inputs. Never source a worker or a launcher from an evidence folder.
"""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import re
import shutil
import subprocess

import yaml

ROOT = Path("workbench/evidence/generated/go2-robust-1216g1")
SOURCE = Path("workbench/research/experiments")
SUPPORT = SOURCE.parent / "support"
GO2 = Path("payload/runtime/docker/sim/app/elesim_sim/robot/go2")
PLANNING = Path("workbench/evidence/curated/planning")
CONFIG = "c8f4e94c3de456d17575b8ae010d985cb19c429b103a05772fa476cf3b42b565"


def config():
    raw = subprocess.check_output(["git", "show", "06c723e9:payload/config/sim/config.yaml"])
    sim = yaml.safe_load(raw)
    section = sim["simulation"]
    for obj, key in [(section["assembly"], "build_dir"), (section["cameras"]["hand_eye"], "config")]:
        obj[key] = obj[key].replace("../../data/", "/opt/elesim/data/")
    data = yaml.safe_dump(sim, sort_keys=False, allow_unicode=True).encode()
    if sha256(data).hexdigest() != CONFIG:
        raise ValueError("study configuration mismatch")
    return data


def worker(path, template, foothold):
    if path == Path("src/control_state.py"):
        source = GO2.parents[1]/"simulation/genesis/control_state.py"
        return subprocess.check_output(["git", "show", "35e5d795:" + str(source)])
    if path.is_relative_to("src/home_gait") or path.name in ("pympc_controller.py", "pympc_jax.py"):
        return subprocess.check_output(["git", "show", "35e5d795:" + str(GO2 / path.relative_to("src"))])
    if path.parent == Path("d100") and path.suffix == ".npz":
        return (template / path).read_bytes()
    if path.name.endswith("_idle.npz"):
        return (PLANNING / path.name).read_bytes()
    if path == Path("go2_repair_gpu.sh"):
        return (SUPPORT / path).read_bytes()
    if path.parent != Path("src") or path.suffix != ".py":
        raise ValueError(path)
    data = (SOURCE / path.name).read_bytes()
    if foothold and path.name == "go2_compound_trial.py":
        hook = b"                from go2_robust_straight_predictive import PredictiveRegression as Regression\n"
        if data.count(hook) != 1:
            raise ValueError("unrecognized trial entry")
        data = data.replace(hook, hook + b"            if 'r_robust_foothold' in case:\n"
                            b"                from go2_robust_foothold import FootholdRegression as Regression\n")
    return data


def check_assembly(cases):
    """All instrumented trials in one GPU process use one immutable model."""
    from workbench.research.experiments.go2_robust_domain import model_key
    if any("physical" in row for row in cases):
        if not all("physical" in row for row in cases) or len({model_key(c) for c in cases}) != 1:
            raise ValueError("separate processes required for different assemblies")


def stage(job):
    if not re.fullmatch(r"(um(?:0[1-9]|1[0-6])|zc0[1-8]|zs0[1-4]|cr02|hd01|ye0[12]|yr01|yd01|wc01|sc01|lu0[12]|lo01|sg0[124]|wi0[124]|rn01|re01|ra0[12345]|xs0[12]|xv0[1-8]|xr0[12]|zq0[1-4]|zt0[1-4]|zv0[1-8]|zu0[1-8]|zm01|us0[1-4]|ur0[1-4]|ue0[24]|up01|ug0[124]|uw0[1-4]|ub0[1-4]|yk0[1-4]|zl0[123]|zy0[1-4]|xb0[1-4]|xc0[34]|xp0[1-689]|xp1[0-9]|xp20|xf0[123]|xe0[5-8]|jg19|jg2[01234567]|gh1[789]|gh20|gh21|gh22)", job):
        raise ValueError("unregistered development batch")
    folder = ROOT / job
    train = job.startswith("xc")
    foothold = job.startswith("jg")
    template = ROOT / ("jg18" if job == "jg19" else "jg19" if foothold else "xc01")
    if job.startswith("gh"):
        template = ROOT/"gh16"
    manifest = folder / "checks/inputs.sha256"
    if (folder / "logs/queue").exists() or any((folder / "results").glob("*")):
        raise ValueError("already executed")
    for sub in ["plans", "src/home_gait", "d100", "logs", "results", "checks"]:
        (folder / sub).mkdir(parents=True, exist_ok=True)
    plan = folder / "plans" / (job + ".json")
    if job.startswith("gh"):
        from workbench.research.experiments import go2_robust_handover_prime as prime
        from workbench.research.experiments import go2_robust_handover_gains as gains
        prior = ROOT.parent/"go2-repair-1215g1"
        if job == "gh20":
            from workbench.research.experiments import go2_robust_handover_yaw as yaw
            cases = yaw.study(prior)
            yaw.paired(cases)
        else:
            cases = gains.study(prior) if job in ("gh19","gh21","gh22") else prime.study(prior, primed=job=="gh18")
        raw = json.dumps(cases, indent=1, sort_keys=True, allow_nan=False) + "\n"
        if plan.exists() and plan.read_text() != raw:
            raise ValueError("changed handover plan")
        plan.write_text(raw)
    elif not train and not foothold:
        if job.startswith("us"):
            from workbench.research.analysis.go2_robust_repeat_public import stage as public_repeat
            cases = public_repeat(folder)
        elif job.startswith(("zs","zc")):
            from workbench.research.analysis import go2_robust_stable_trials as stable
            cases = stable.plan(folder)
            directory = "consensus" if job.startswith("zc") else "stable"
            for name, sha in stable.models(folder).items():
                src = stable.checked_path(ROOT, "checks/"+directory+"/"+name+".npz", sha)
                shutil.copyfile(src,folder/"plans"/src.name)
        elif job.startswith(("wc","sc","lo","sg","wi","zl","zy","yk","ub","uw","ug","ue")):
            if job.startswith("ue"):
                from workbench.research.analysis.go2_robust_edge_trials import sources
            elif job.startswith("ug"):
                from workbench.research.analysis.go2_robust_brake_wrench_trials import inactive as sources
            elif job.startswith(("ub","uw")):
                from workbench.research.analysis.go2_robust_decel_balance import sources
            elif job.startswith("yk"):
                from workbench.research.analysis.go2_robust_support_probe import sources
            elif job in ("wc01","sc01"):
                from workbench.research.analysis.go2_robust_shape_controls import sources
            elif job == "lo01":
                from workbench.research.analysis.go2_robust_load_order import sources
            elif job.startswith("sg"):
                from workbench.research.analysis.go2_robust_shape_guard import sources
            elif job.startswith("wi"):
                from workbench.research.analysis.go2_robust_pair_width import sources
            elif job.startswith("zy"):
                from workbench.research.analysis.go2_robust_settle_probe import sources
            else:
                from workbench.research.analysis.go2_robust_receive_pulse import sources
            cases = []
            for c, file, row in sources(ROOT, job):
                actor = row["actor"]+".npz"
                shutil.copyfile(file.parents[1]/"plans"/actor, folder/"plans"/actor)
                cases.append(c)
        elif job == "zm01":
            from workbench.research.analysis.go2_robust_plate_probe import plan as plate_plan
            from workbench.research.experiments import go2_robust_plate_probe as probe
            cases = plate_plan(ROOT, stage=True)
            asset = Path("payload/data/models/assemblies/zed-mini")/probe.PLATE
            if sha256(asset.read_bytes()).hexdigest() != probe.NEW:
                raise ValueError("unexpected current plate")
            shutil.copyfile(asset, folder/"plans/plate_mesh.obj")
            shutil.copyfile(ROOT/"xe01/plans/xc01.npz", folder/"plans/xc01.npz")
        elif job.startswith(("xr","zq","zt","ur","um")):
            from workbench.research.experiments.go2_robust_brake_refit import plan_pair
            index = int(job[-1])-1
            if job.startswith("um"):
                from workbench.research.experiments.go2_robust_payload_plan import registered
                cases, parent = registered(ROOT, job)
            elif job.startswith(("zq","zt","ur")):
                if job.startswith("ur"):
                    from workbench.research.experiments.go2_robust_repeat_plan import registered, SEEDS
                elif job.startswith("zt"):
                    from workbench.research.experiments.go2_robust_settle_plan import registered, SEEDS
                else:
                    from workbench.research.experiments.go2_robust_phase_pair import registered, SEEDS
                cases = registered(ROOT, SEEDS[index//2])[0][index%2]
                parent = ROOT/("xc"+job[2:])
            else:
                cases = plan_pair(ROOT, 1216201)[index]
                parent = ROOT/("xb01","xb02")[index]
            report = json.loads((parent/"checks/training.json").read_text())
            actor = parent/"results"/(report["role"]+"-v2.npz")
            if (sha256(actor.read_bytes()).hexdigest() != report["stats"]["actor"]
                    or any(c["robust"]["sha256"] != report["stats"]["actor"]
                           or c["robust"]["path"] != "/trial/plans/initial.npz" for c in cases)):
                raise ValueError("inconsistent warm start")
            shutil.copyfile(actor,folder/"plans/initial.npz")
        elif job.startswith("xb"):
            from workbench.research.experiments.go2_robust_brake_first import brake_first
            index = int(job[-1])-1
            initial = template / "plans/initial.npz"
            sha = sha256(initial.read_bytes()).hexdigest()
            if sha != "c1acc581bbe8285f00837191798de9ebfd3b28537a6a0c88fb2270b26c780f62":
                raise ValueError("changed initial actor")
            shutil.copyfile(initial, folder/"plans/initial.npz")
            cases = brake_first(ROOT, 1216201+index//2, index % 2 == 0, sha)
        elif job=="hd01":
            from workbench.research.analysis.go2_robust_hold_study import plan as hold_plan
            cases = hold_plan(folder,stage=True)
        elif job.startswith("ye"):
            from workbench.research.analysis.go2_robust_front_arc import register
            cases = register(folder, stage=True)
        elif job=="yr01":
            from workbench.research.analysis.go2_robust_rear_clock import register
            cases = register(folder,stage=True)
        elif job=="yd01":
            from workbench.research.analysis.go2_robust_clock_cross import register
            _, cases = register(folder, stage=True)
        elif job=="up01":
            from workbench.research.analysis.go2_robust_preload_probe import register
            cases=[c for c,_,_ in register(folder,stage=True)]
        elif job in ("lu01","lu02"):
            from workbench.research.analysis.go2_robust_axle_order import register
            cases=[c for c,_,_ in register(folder,stage=True)]
        elif job=="rn01":
            from workbench.research.analysis.go2_robust_brake_neighbours import register
            _, cases = register(folder,stage=True)
        elif job=="re01":
            from workbench.research.analysis.go2_robust_reverse_split import registration
            cases = [c for c, _, _ in registration(folder,stage=True)]
        elif job=="ra05":
            from workbench.research.analysis.go2_robust_rail_split import registration
            cases = registration(folder,stage=True)
        elif job=="ra04":
            from workbench.research.analysis.go2_robust_brake_sweep import registration
            cases = registration(folder, stage=True)
        elif job=="ra03":
            from workbench.research.analysis.go2_robust_rail_contrast import registration
            cases = registration(folder, stage=True)
        elif job.startswith("ra"):
            from workbench.research.analysis.go2_robust_rail import plan as rail_plan
            cases = rail_plan(folder,stage=True)
        elif job.startswith("xs"):
            from workbench.research.analysis.go2_robust_safe_credit import plan as filtered
            cases = filtered(folder,stage=True)
        elif job == "cr02":
            from workbench.research.analysis.go2_robust_switch_pair import registration
            _, cases = registration(folder, stage=True)
        elif job.startswith("xf"):
            from workbench.research.analysis import go2_robust_public_domains as public
            _, cases, _ = public.registration(folder, "xd"+job[2:], "xc01", "xc02",
                                              stage=True, training_support=True)
        elif job.startswith("xp"):
            if job in ("xp09","xp10"):
                from workbench.research.analysis.go2_robust_receive_ramp import by_assembly
                batch = "xf01"
                cases, _ = by_assembly(ROOT, job)
                for source in ("plans/initial.npz", "results/dr-1216201-v1.npz"):
                    shutil.copyfile(ROOT/"xb01"/source, folder/"plans"/Path(source).name)
            elif job == "xp08":
                from workbench.research.analysis.go2_robust_retry_guard import plan as guard_plan
                batch = "xf01"
                cases = guard_plan(ROOT)
                shutil.copyfile(ROOT/"xb01/plans/initial.npz", folder/"plans/initial.npz")
            elif job in ("xp11","xp12"):
                from workbench.research.analysis.go2_robust_retry_release import assembly_cases
                batch = "xf03"
                cases = assembly_cases(ROOT,job)
                shutil.copyfile(ROOT/"xb01/plans/initial.npz", folder/"plans/initial.npz")
            elif job == "xp06":
                from workbench.research.analysis.go2_robust_pitch_training import plan as training_plan
                batch = "xb01"
                cases = training_plan(ROOT)
            elif job == "xp05":
                from workbench.research.analysis.go2_robust_pitch_relief import plan as pitch_plan
                batch = "xf03"
                cases = pitch_plan(ROOT)
            elif job == "xp16":
                from workbench.research.analysis.go2_robust_initial_feet import plan as feet_plan
                batch = "xv01"
                cases = feet_plan(ROOT)
            elif job in ("xp15","xp18","xp19","xp20"):
                from workbench.research.analysis.go2_robust_switch_retry import plan as retry_switch
                batch = "cr02"
                cases = retry_switch(ROOT, job)
            elif job == "xp14":
                from workbench.research.analysis.go2_robust_switch_phases import plan as ablate_switch
                batch = "cr02"
                cases = ablate_switch(ROOT)
            elif job == "xp13":
                from workbench.research.analysis.go2_robust_lateral_ramp import plan as ramp_plan
                batch = "xe01"
                cases = ramp_plan(ROOT)
            elif job == "xp04":
                from workbench.research.analysis.go2_robust_swing_brake import plan as swing_plan
                batch = "xe01"
                cases = swing_plan(ROOT)
            elif job == "xp01":
                from workbench.research.analysis.go2_robust_phase_intervention import xc_plan
                batch = "xe01"
                cases = xc_plan(ROOT)
            else:
                from workbench.research.analysis.go2_robust_boundary_intervention import plan as boundary_plan, registration
                batch = registration(job)[0]
                cases = boundary_plan(ROOT, job)
            actors = ("initial.npz",) if job == "xp06" else ("xc01.npz", "xc02.npz")
            if job in ("xp16", "xp17"):
                actors = ("xb01.npz", "xb02.npz")
            for actor in actors:
                shutil.copyfile(ROOT / batch / "plans" / actor, folder / "plans" / actor)
        else:
            from workbench.research.analysis import go2_robust_compare as compare
            from workbench.research.analysis import go2_robust_public_domains as public
            index = (int(job[-1])-1) % 4
            if job.startswith("xe"):
                dr, nominal = "xc03", "xc04"
            elif job.startswith("zu"):
                dr, nominal = ("zt01", "zt02") if int(job[-1]) <= 4 else ("zt03", "zt04")
            elif job.startswith("zv"):
                dr, nominal = ("zq01", "zq02") if int(job[-1]) <= 4 else ("zq03", "zq04")
            elif int(job[-1]) <= 4:
                dr, nominal = "xb01", "xb02"
            else:
                dr, nominal = "xr01", "xr02"
            if index:
                _, cases, _ = public.registration(folder, f"xd0{index}", dr, nominal, stage=True, training_support=True)
            else:
                cases = compare.evaluation_plan(folder, ROOT/"vc11", ROOT/dr, ROOT/nominal)
        split = "train" if job.startswith(("xb","xr","zq","zt","ur","um")) or job in ("ra02","hd01","rn01","lu01","lu02","up01") else "development"
        if any(row.get("split") != split for row in cases):
            raise ValueError("not public development")
        raw = json.dumps(cases, indent=1, sort_keys=True, allow_nan=False) + "\n"
        if plan.exists() and plan.read_text() != raw:
            raise ValueError("plan already registered with other content")
        plan.write_text(raw)
    if not plan.exists():
        raise ValueError("missing plan")
    check_assembly(json.loads(plan.read_text()))
    if train:
        original = manifest.with_name("registered.sha256")
        if not original.exists():
            subprocess.run(["sha256sum", "--quiet", "-c", "checks/inputs.sha256"], cwd=folder, check=True)
            shutil.copyfile(manifest, original)
        template = folder
    else:
        original = template / "checks/inputs.sha256"
    payload = {Path("study-config.yaml"): config()}
    for line in original.read_text().splitlines():
        digest, name = line.split()
        path = Path(name)
        if name == "study-config.yaml":
            continue
        if path.parent == Path("plans"):
            if train and sha256((folder/path).read_bytes()).hexdigest() != digest:
                raise ValueError("changed training registration")
            continue
        data = worker(path, template, foothold)
        allowed = {"go2_repair_gpu.sh"}
        if foothold:
            allowed.update({"go2_robust_vertical.py", "go2_robust_foothold.py"})
        if path.name not in allowed and sha256(data).hexdigest() != digest:
            raise ValueError(name)
        payload[path] = data
    if job.startswith("gh"):
        for name in ("go2_robust_handover_prime.py", "go2_robust_handover_gains.py"):
            payload[Path("src")/name] = (SOURCE/name).read_bytes()
    if job == "zm01":
        name = "go2_robust_plate_probe.py"
        payload[Path("src")/name] = (SOURCE/name).read_bytes()
    if job == "gh22":
        name = "go2_robust_handover_fused_measured.py"
        payload[Path("src")/name] = (SOURCE/name).read_bytes()
    if job in ("gh21","gh22"):
        name = "go2_robust_handover_submit.py"
        payload[Path("src")/name] = (SOURCE/name).read_bytes()
    if job in ("jg26", "jg27"):
        name = "go2_robust_brake_swap.py"
        payload[Path("src")/name] = (SOURCE/name).read_bytes()
    if job == "gh20":
        name = "go2_robust_handover_yaw.py"
        payload[Path("src")/name] = (SOURCE/name).read_bytes()
    if job=="ra04":
        name = "go2_robust_brake_sweep.py"
        payload[Path("src")/name] = (SOURCE/name).read_bytes()
    if job.startswith("ra"):
        name = "go2_robust_rail.py"
        payload[Path("src")/name] = (SOURCE/name).read_bytes()
    if job=="hd01":
        for name in ("go2_robust_hold_drag.py","go2_robust_hold_policy.py","go2_robust_rail.py"):
            payload[Path("src")/name] = (SOURCE/name).read_bytes()
    extensions = {
        "jg20": ("load_projection", "ProjectionRegression"),
        "jg21": ("front_lead", "FrontRegression"),
        "jg22": ("first_support", "FirstSupportRegression"),
        "jg23": ("brake_swap", "SwapRegression"),
        "jg27": ("rear_axis", "RearRegression"),
        "jg26": ("catch_balance", "CatchRegression"),
        "jg25": ("brake_swap", "SwingRegression"),
        "jg24": ("brake_swap", "SwapRegression"),
    }
    if job in extensions:
        suffix, controller = extensions[job]
        trial = Path("src/go2_compound_trial.py")
        hook = b"from go2_robust_foothold import FootholdRegression as Regression"
        if payload[trial].count(hook) != 1:
            raise ValueError("unexpected foothold alias")
        payload[trial] = payload[trial].replace(
            hook, f"from go2_robust_{suffix} import {controller} as Regression".encode())
        if job in ("jg23", "jg24", "jg25", "jg26", "jg27"):
            payload[trial] = payload[trial].replace(b"if 'r_robust_foothold' in case:",
                                                     b"if 'r_swap' in case:")
        if job == "jg22":
            payload[trial] = payload[trial].replace(b"if 'r_robust_foothold' in case:",
                                                     b"if 'r_first_support' in case:")
        module = f"go2_robust_{suffix}.py"
        payload[Path("src")/module] = (SOURCE/module).read_bytes()
    if job=="yr01":
        name="go2_robust_rear_clock.py"
        payload[Path("src")/name]=(SOURCE/name).read_bytes()
        path=Path("src/go2_compound_trial.py")
        hook=b"        forward_stop = RepairFinish(gait.ref,stand,case['event_stop'])"
        if payload[path].count(hook)!=1:
            raise ValueError("unrecognized forward route")
        payload[path]=payload[path].replace(hook,b"""        from go2_robust_rear_clock import RearClock
        forward_stop = RearClock(gait.ref,stand,case['event_stop'])""")
        compile(payload[path],str(path),"exec")
    if job.startswith(("ur","us","um")) or job=="lu01":
        from workbench.research.experiments.go2_robust_repeat_plan import worker as repeat_worker
        path = Path("src/go2_robust_context.py")
        payload[path] = repeat_worker(payload[path])
        compile(payload[path], str(path), "exec")
    if job.startswith("ue"):
        name = "go2_robust_fore_edge.py"
        payload[Path("src")/name] = (SOURCE/name).read_bytes()
        path = Path("src/go2_compound_trial.py")
        hook = b"            landing = finish.command(sensed,tau) if finish and age>=24 else None"
        if payload[path].count(hook) != 1:
            raise ValueError("unexpected handoff")
        payload[path] = payload[path].replace(hook, b"""            from go2_robust_fore_edge import short_front
            wait = (entry is None and 24 <= age < 36 and last[0] > 0
                    and short_front(sensed.feet[0], sensed.pos[0], sensed.world_velocity[0],
                                    sensed.rpy[0,2], sensed.loads[0]))
            landing = finish.command(sensed,tau) if finish and age>=24 and not wait else None""")
        compile(payload[path],str(path),"exec")
    if job.startswith(("uw","ug")):
        for name in ("go2_robust_brake_wrench.py","go2_robust_settle_shear.py"):
            payload[Path("src")/name] = (SOURCE/name).read_bytes()
        path = Path("src/go2_robust_control.py")
        hook = b"from go2_robust_context import ContextPolicy"
        if payload[path].count(hook) != 1:
            raise ValueError("unexpected actor import")
        replacement=b"from go2_robust_brake_wrench import WrenchPolicy as ContextPolicy"
        if job.startswith("ug"):
            name="go2_robust_brake_probe.py"
            payload[Path("src")/name]=(SOURCE/name).read_bytes()
            replacement=b"from go2_robust_brake_probe import BrakeProbe as ContextPolicy"
        payload[path]=payload[path].replace(hook,replacement)
        compile(payload[path], str(path), "exec")
    if job.startswith("ub"):
        for name in ("go2_robust_decel_balance.py","go2_robust_support_couple.py","go2_robust_settle_shear.py"):
            payload[Path("src")/name] = (SOURCE/name).read_bytes()
        path = Path("src/go2_robust_control.py")
        hook = b"from go2_robust_context import ContextPolicy"
        if payload[path].count(hook) != 1:
            raise ValueError("unexpected actor import")
        payload[path] = payload[path].replace(
            hook, b"from go2_robust_decel_balance import BalancePolicy as ContextPolicy")
        compile(payload[path], str(path), "exec")
    if job.startswith(("zs","zc")):
        name = "go2_robust_stable_context.py"
        payload[Path("src")/name] = (SOURCE/name).read_bytes()
        path = Path("src/go2_robust_control.py")
        hook = b"from go2_robust_context import ContextPolicy"
        if payload[path].count(hook) != 1:
            raise ValueError("missing standalone actor import")
        payload[path] = payload[path].replace(
            hook, b"from go2_robust_stable_context import StablePolicy as ContextPolicy")
        compile(payload[path], str(path), "exec")
    if job == "xp16":
        for target in ("trial", "finish"):
            path = Path("src")/f"go2_compound_{target}.py"
            payload[path] = subprocess.check_output(
                ["patch", "--fuzz=0", "--silent", "-o", "-", str(SOURCE/path.name),
                 str(SOURCE/f"go2_robust_initial_feet_{target}.patch")])
            compile(payload[path],str(path),"exec")
    if job in ("xp08", "xp09", "xp10", "xp11", "xp12", "xp15", "xp18", "xp19","xp20"):
        trial = Path("src/go2_compound_trial.py")
        module = "go2_robust_receive_ramp" if job in ("xp09", "xp10") else "go2_robust_retry_release"
        if job in ("xp15","xp18","xp19","xp20"):
            module = "go2_robust_switch_retry"
            if job == "xp20":
                name = "go2_robust_veto_retry.py"
                payload[Path("src")/name] = (SOURCE/name).read_bytes()
        if job in ("xp09", "xp10"):
            payload[Path("src")/(module+".py")] = (SOURCE/(module+".py")).read_bytes()
        payload[trial] = subprocess.check_output(
            ["patch", "--fuzz=0", "--silent", "-o", "-", str(SOURCE/trial.name),
             str(SOURCE/(module+".patch"))])
        compile(payload[trial], str(trial), "exec")
    if job.startswith(("wc","sc","lo","lu","sg","wi","zl","zy","yk","ye")) or job in ("xp04", "xp05", "xp06", "xp13"):
        module = {"xp04": "go2_robust_swing_brake", "xp13": "go2_robust_lateral_ramp"}.get(
            job, "go2_robust_axle_order" if job.startswith("lu") else
            "go2_robust_load_order" if job == "lo01" else
            "go2_robust_shape_guard" if job.startswith(("sc","sg")) else
            "go2_robust_pair_width" if job.startswith(("wc","wi")) else
            "go2_robust_settle_shear" if job.startswith("zy") else
            "go2_robust_front_arc" if job.startswith("ye") else
            "go2_robust_support_couple" if job.startswith("yk") else
            "go2_robust_receive_pulse" if job.startswith("zl") else "go2_robust_pitch_relief")
        payload[Path("src")/(module+".py")] = (SOURCE/(module+".py")).read_bytes()
        trial = Path("src/go2_compound_trial.py")
        payload[trial] = subprocess.check_output(
            ["patch", "--fuzz=0", "--silent", "-o", "-", str(SOURCE/trial.name),
             str(SOURCE/(module+".patch"))])
        compile(payload[trial], str(trial), "exec")
    if job=="up01":
        name="go2_robust_preload_probe.py"
        payload[Path("src")/name]=(SOURCE/name).read_bytes()
        target=Path("src/go2_compound_trial.py")
        hook=b"                    landing=robust.target(k,sensed,u,landing,True,finish.phase)"
        if payload[target].count(hook)!=1:
            raise ValueError("unexpected position servo")
        payload[target]=payload[target].replace(hook,
            b"                    from go2_robust_preload_probe import command as preload_command\n"
            b"                    landing=preload_command(finish,landing,case['preload_probe'])\n"+hook)
        compile(payload[target],str(target),"exec")
    if job.startswith("lu"):
        name = "go2_robust_tripod_order.py"
        payload[Path("src")/name] = (SOURCE/name).read_bytes()
    if job.startswith("yk"):
        name = "go2_robust_settle_shear.py"
        payload[Path("src")/name] = (SOURCE/name).read_bytes()
    for path, data in payload.items():
        (folder/path).write_bytes(data)
    paths = set(payload) | {p.relative_to(folder) for p in (folder/"plans").iterdir()}
    manifest.write_text("".join(f"{sha256((folder/p).read_bytes()).hexdigest()}  {p}\n" for p in sorted(paths)))
    print(job, len(json.loads(plan.read_text())), sha256(plan.read_bytes()).hexdigest())


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("jobs", nargs="+")
    for name in parser.parse_args().jobs:
        stage(name)
