"""Resolve immutable v3 checkpoints after all four training runs are verified."""
import json
from pathlib import Path
from workbench.tools.bench.evidence import digest
from workbench.tools.bench.runner import verify

PUBLIC = "7c7a1235ee64a0a2b459e5b8945c5bd7e014915522ab06b722927f25e39884c7"
FOUNDATION = "a484c39da64c1d3826eb6ca7bc121ea153b9273a68595062351a751e0fe559cc"
SUPPORTED = "1a051444a0e343201570249f2a9b3f0ac16b985dacc0466569a7328e91e338ac"
ARM_SCREEN = {
    "carriage":"d1d341048f58ce707dd1ecfad95c2d206f446114d40fe071067684897e7117fb",
    "proximal":"c2cd49c737f4336c080c43dbf90982530fb7ddd4de289f79114bfc3334834bbd",
    "friction":"3f8b247771cd3ef0d9e2dedbfbc50dce56123b355bf79f0fc450187542c921b4",
}
SUPPORT_INPUTS = {
    "go2_compound_trial.py":"6e24b813948aef63c4b659f56b7e2e9414592ac26f60f372aebf29e9073837b6",
    "go2_gen2_walk_support.py":"1b7d767128c459ea6abc20c2bb561772d03220b8917547af34e49595f8e6c760",
    "go2_gen2_support.py":"5d2f162d7e74db3845d54feea70326efc351ac27d88b315920e5950f96714509",
    "go2_gen2_static.py":"40847256319873d8657d0f075c7453f383b07a635c8175be263c70faef4b98fd",
}
BLOCKS = {
    "nom226101": "4ad7312c7fd4356067300c1b24404d53971fff206f41e3d7811a3d2a9395e284",
    "dr226101": "66aa0b797410d0a1133c829d1e07a09ae108a1c5a5081a9dca03f512f769514e",
    "nom226102": "1b6708e3b9094e51593fc1e0a7daf68f16b5d9e05eecb531870f0c046dc3dbbe",
    "dr226102": "3466a4c56df03bf80fe329ec5fe89069d4697b990f4815370723c59f2e096610",
}
ARM_INPUTS = {
    **SUPPORT_INPUTS,
    "go2_compound_trial.py":"b898d84ba9cbfeba741980bb6a4efdd421c4fe1103ac984fb84f590c73482cdf",
    "go2_gen2_walk_support.py":"d2688a5793be2cc8990fa635b8ba0b73d1cb52403a8d23b173c3267567829ae4",
    "go2_gen2_moving.py":"a9fb781865c37cc9f8cc3621e7b7c3b582f19ab859e5bfeba1b424afc9a9c87a",
    "go2_gen2_inverse.py":"07e1734cf3260c23f34b3819578d5c2ffbdcd3628660ffdaa01809ce37359a77",
    "go2_gen2_arm_table.py":"3fb6745d7d3f99283b5397a0a86c6de2b1096afad09b5c36e332221e81676c5c",
}


def arm_panel(public, mode):
    if digest(public)!=PUBLIC or mode not in ARM_SCREEN:
        raise ValueError("wrong arm panel source or mode")
    return [dict(c,gen2_dynamic_support=mode) if c.get("dynamic")
            else dict(c,gen2_walk_support="gravity") for c in json.loads(public.read_text())]


ALIGNED_BLOCKS = {
    "dr226101": "a7ba8a9cac7f11b398fc3651c67caf90feba6ccc35c04aef17dd9f8e8a33f30d",
    "nom226101": "92a0786fd08b90644062d63ed70e3e8b5d346772054725a9a7daa835854897f8",
    "dr226102": "7b075eee0fdb506a818fe98a29b82a6c1f3a97ddad3fd765c0c13bd49fa5e442",
    "nom226102": "d75647dc80311b3eefcd63e72fcbc35aad8a285c5f7b33d32d7592d69a1abced",
}
DEV_PANELS = {
    "dev16a0": "15ebc8c60025841412313b08f89fbf0af752843c6189a02dd8dba4269744ed35",
    "dev16a1": "cc75867a4b8c391f144177252ad58989b692bad879f8dfa6ed3751d67d801753",
    "dev16a2": "4f30ab468710fcd5a5f22c65d925203bca85ecf5bd8d1e971877918a1d788535",
    "dev16a3": "9168d0dc6aced13a5977b312a0fc52b0cc3b9f7c45860168eda457aedf15591a",
    "dev16b0": "d2d13af2fd9e963c04490a9389af398d8e39645df4ce8abfe713cf9128522db8",
    "dev16b1": "5be1be400b7e8a894c151915bd8bd191c49069d3cdd4c3c93e385923fa978668",
    "dev16b2": "0df9f9b2b14c4be1d223bc6e352b1b280a705c023eb3647dcac603ee6786792a",
    "dev16b3": "fb4673133c379fcb446183d11632011bc5cd28c02864aef361c077bf7ce26b04",
}
HISTORY = {"history16": "a94ab72d9cb79d661cf6efb85d53c687af71157ab98c61de836bda16a5f63ade"}
ALIGNED_PANELS = {"ablation16": SUPPORTED, **DEV_PANELS, **HISTORY, "arm16": ARM_SCREEN["carriage"], "support16": SUPPORTED}
ALIGNED_INPUTS = {
    **ARM_INPUTS,
    "go2_compound_trial.py": "53dfe3482aa4c356328e21363551d28e2a6b15c1d1515f7075445515e92d85ef",
    "go2_robust_train.py": "a9714486c3491c072afd5d2f1f37aad64a65de68904e3f6c4d3b40e708d56fbc",
}


def resolve(root):
    inputs = {}
    aligned = root.name in ALIGNED_PANELS
    blocks = ALIGNED_BLOCKS if aligned else BLOCKS
    for tag, stamp in blocks.items():
        job = ("aligned16-" if aligned else "") + tag
        run = root.parent/("jobs-"+job)/"optimized"
        m = verify(run)
        data = run/"work/trials"
        results = data/"results"
        if (not m["accepted"] or m["inputs"]["cases"]["."]["sha256"] != stamp
                or m["executor"]["gpu_uuid"] != "GPU-bad354e5-f275-d990-caab-8aa0025827d1"):
            raise ValueError("unexpected training run")
        ledger = json.loads((results/(tag+".json")).read_text())
        parent = digest(data/"zero.npz")
        if len(ledger) != 3:
            raise ValueError("missing block")
        if aligned:
            audit = json.loads((run.parent/"training-audit.json").read_text())
            if ([x["sha256"] for x in audit["gradient"]] != [x["to_sha256"] for x in ledger]
                    or audit["replayed"] != sum(len(x["trajectories"]) for x in ledger)
                    or audit["arm_trials"] != audit["arm_delivered"]):
                raise ValueError("unverified support training")
        for i, entry in enumerate(ledger):
            path = results/f"{tag}-v{i+1}.npz"
            if (entry["batch"] != i or entry["from_sha256"] != parent
                    or entry["steps"] != 25600 or entry["to_sha256"] != digest(path)
                    or sum(t["steps"] for t in entry["trajectories"]) != 25600):
                raise ValueError("invalid checkpoint ancestry")
            parent = entry["to_sha256"]
        inputs[tag] = str(path.resolve())
    return inputs


def build(public, inputs):
    registry=digest(public)
    panel=public.parents[1].name
    aligned=panel in ALIGNED_PANELS
    if aligned and registry!=ALIGNED_PANELS[panel]:
        raise ValueError("wrong aligned panel")
    arm = registry in ARM_SCREEN.values() or panel in DEV_PANELS or panel in HISTORY
    if (not arm and registry not in (PUBLIC,FOUNDATION,SUPPORTED)) or set(inputs) != set(BLOCKS):
        raise ValueError("wrong screen definition")
    cases = []
    for c in json.loads(public.read_text()):
        if panel == "armscreen15" or (aligned and panel != "ablation16"):
            from .go2_gen2_criteria import registered
            c = registered(c)
        cases.append(dict(c,name="base-"+c["name"],gen2_screen="base"))
        for tag in BLOCKS:
            p = Path(inputs[tag])
            policy = dict(mode="gen2",path=str(p),sha256=digest(p))
            for label in ([tag, "off"+tag[2:]] if tag.startswith("dr") else [tag]):
                spec = dict(c,name=label+"-"+c["name"],gen2_screen=label,robust=policy)
                if label.startswith("off"):
                    spec["ablate"] = "off"
                cases.append(spec)
    flag = public.with_name("terminal.sha256")
    late = public.with_name("late.sha256")
    angular=public.with_name("angular135.sha256")
    if angular.exists():
        code=public.parents[1]/"workbench/research/experiments/go2_gen2_terminal.py"
        if (not flag.exists() or not code.is_file() or digest(code)!=angular.read_text().strip()
                or digest(code)!="d7edfba96e99a6a197864bab414640a47d3f8ee207b8aa51e616596ddce6b7a3"):
            raise ValueError("unregistered angular gain")
    if registry==SUPPORTED or arm:
        folder=public.parents[1]/"workbench/research/experiments"
        required=ALIGNED_INPUTS if aligned else ARM_INPUTS if arm else SUPPORT_INPUTS
        if not flag.exists() or any(digest(folder/name)!=h for name,h in required.items()):
            raise ValueError("arm support differs from the verified D2 run")
        if arm and (not angular.is_file() or late.exists() or panel not in ("armscreen15","arm16",*DEV_PANELS,*HISTORY)):
            raise ValueError("unregistered moving-arm screen")
    if registry in (FOUNDATION,SUPPORTED) and flag.exists():
        terminal=public.parents[1]/"workbench/research/experiments/go2_gen2_terminal.py"
        expected=panel if panel=="ablation16" else "support16" if aligned else "support12" if registry==SUPPORTED else "foundation02"
        if ((public.parents[1].name!=expected or not angular.exists()) or not terminal.is_file() or
                digest(terminal)!="d7edfba96e99a6a197864bab414640a47d3f8ee207b8aa51e616596ddce6b7a3"):
            raise ValueError("unregistered terminal regression")
    if registry in (FOUNDATION,SUPPORTED) and late.exists():
        raise ValueError("unexpected controller for unmodified stage zero")
    if late.exists():
        code=public.parents[1]/"workbench/research/experiments/go2_robust_control.py"
        if flag.exists() or digest(code)!=late.read_text().strip():
            raise ValueError("unexpected late intervention")
        return late_cases(cases)
    if flag.exists():
        observer=public.parents[1]/"workbench/research/experiments/go2_gen2_rebound.py"
        if flag.read_text().strip()!=digest(observer) or digest(observer)!="b51b9f2aee9b4f33b1c61300408688045f16417162b0bbe9e88c50dd8a4b8d9a":
            raise ValueError("unregistered terminal detector")
        cases = [dict(c,gen2_terminal="angular135" if angular.exists() else True) for c in cases]
    if panel=="ablation16":
        return support_ablations(cases)
    return cases


def support_ablations(cases):
    tests = []
    for c in cases:
        if c["name"] not in ("dr226101-d2-DQ-385","nom226102-d2-WQ-432"):
            continue
        tests.append(c)
        for role in ("off_walk","off_prebrake","off_decel","off_land",
                     "off_last_place","off_settle","off_last_both"):
            tests.append(dict(c,name=role+"-"+c["name"],ablate=role))
    if len(tests)!=16 or len({x["name"] for x in tests})!=16:
        raise ValueError("missing ablation case")
    return tests


def late_cases(cases):
    out=[]
    for c in cases:
        if c["gen2_screen"] not in BLOCKS or not c["name"].endswith(("-turn-AQ","-turn-DE")):
            continue
        out.append(c)
        for role in ("off_last_place","off_settle","off_last_both"):
            out.append(dict(c,name=role+"-"+c["name"],ablate=role))
    if len(out)!=32 or len({r["name"] for r in out})!=32:
        raise ValueError("missing original or masked arm")
    return out
