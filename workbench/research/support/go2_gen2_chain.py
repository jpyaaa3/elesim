"""Detached, single-GPU installation checks. Each verified job authorizes its successor."""
from pathlib import Path
import argparse
import fcntl
import json
import os
import shutil
import subprocess
import time
import threading

from workbench.tools.bench.catalog import Plan, Stage, ROOT
from workbench.tools.bench.compose import ComposeExecutor
from workbench.tools.bench.evidence import digest, write_json
from workbench.tools.bench.runner import run, verify


def probes():
    sim = ROOT/"payload/runtime/docker/sim/app"
    for job, src, expected in (
        ("installed", {}, "e20b48875b988af486878158be0b5d82179da7dca3d3ace8405864bc6c068d55"),
        ("current", {"sim_source": str(sim)}, digest(sim/"elesim_sim/runtime.py")),
    ):
        stage = Stage(job, "workbench.research.experiments.go2_gen2_probe",
                      ("{run}/probe/runtime.json", expected), role="sim", gpu=True,
                      inputs=tuple(src), writes=("probe",), runtime_sources=tuple(src))
        yield Plan(job, "walking", {"probe": "GPU and source only"}, src, {}, [stage], "probe/runtime.json")


def motion(optimized):
    paths = {"sim_source":"payload/runtime/docker/sim/app",
             "protocol_source":"payload/runtime/common/protocol",
             "model":"payload/data/models/assemblies/zed-mini",
             "arm_camera":"payload/data/calibration/cameras/zed_mini.hand_eye.json",
             "sim_yaml":"payload/config/sim/config.yaml",
             "research":"workbench/research/experiments",
             "cases":"plans/d2.json"}
    extra=()
    if optimized:
        paths["engine"]="../engine-input"
        extra=("--engine","{engine}")
    inputs = {k:str((ROOT/v).resolve()) for k,v in paths.items()}
    records=json.loads(Path(inputs["cases"]).read_text())
    motion_probes=bool(records) and all("gen2_probe" in c for c in records)
    motor = bool(records) and all(c.get("robust", {}).get("mode") == "pulse" for c in records)
    replay = bool(records) and all(c.get("gen2_replay") for c in records)
    if ROOT.name in ("screen36arm", "screen36tip", "screen36hug"):
        from .go2_gen2_stage_two import registered
        parents, expected = registered(ROOT)
        if not optimized or records != expected:
            raise ValueError("unregistered stage-two comparison")
        inputs.update(parents)
    elif ROOT.name.startswith("block34-") or any(c.get("stratum") in ("load_arm","arm_switch","load","edge") and "train_block" in c for c in records):
        from .go2_gen2_loaded_schedule import registered
        if not optimized:
            raise ValueError("optimized load training only")
        inputs["parent"]=str(registered(ROOT))
        extra += ("--parent","{parent}")
    elif any("gen2_carry" in c and "gen2_screen" in c for c in records):
        from .go2_gen2_transport import registered
        parents, expected = registered(ROOT)
        if not optimized or records != expected:
            raise ValueError("unregistered transport comparison")
        inputs.update(parents)
    elif any("gen2_carry" in c for c in records):
        if not optimized or digest(Path(inputs["cases"])) not in (
                "6df0747a229862a3381750df268cb50b218e2445d8a76109f4e715807a34cf2e",
                "ef4bde784e78e0e19d99b4da70874cf1b8bbf63eb96a5968520d1251c4828cbd",
                "bb75ad7b10786662a540a8ee92b7cdaec8869441b88c3a7d150c8808e183e705",
                "0f96c28af43760e532ec1983de04dc479a4cbdc6161fa24f20495c906bf3afe8",
                "84bd50b52a06e4a142407cd7c8af76fe647c26ee1d523213093a33a81b522d32",
                "f94e840c79dce1571b543935951d864e2b5f08dcc2b9a07f08b952b82eaac679",
                "d7c2f980dd6626da5c436fb1b1030bc09820e49e75169a84f8ef0385dfc8a19c",
                "2e1388df4f87d343fee43da73d2fce1ed45b8af89973a47b74d13ddc02c064f9"):
            raise ValueError("unregistered held transport")
    elif replay:
        if not optimized or digest(Path(inputs["cases"])) != "1c2bd0d215c159e2074150bcdb1ca81305ae5e172034ee19de1d5e534da3bd03":
            raise ValueError("invalid native replay plan")
    elif len(records) == 1 and records[0].get("gen2_static"):
        if not optimized or digest(Path(inputs["cases"])) not in (
                "c4fed633380b6c9eb6cbcd653aecb1b973281eaa19b99e423a859f9f5c0eeb3e",
                "6dfc0b721785967059fdd0c582e8114757e655167ffd1838beb8eb42103b2690",
                "753c90a595509f103ce19a24097d6fcbb7a83dc8de2ba7114c95aba417102434",
                "6897fdd110bee9e2c422508b29b858ae6c0fde5e49f368375c571356918289a5",
                "cc6b07ae6f76fade5fa3b81285ff3a21adc85591ff24caa285ed80218c5f4b64",
                "f5b63ca37cf7df9af206315bb4b760571ea4b0a8b4a2201552923952337ddfca",
                "3dcc272b890f3513b7bfb6042884de320a766a00da14b4dd23e5b6de332b7fe9",
                "e03480295071ad423698449202f9b1149dd8c536c11cbda98e24d3ddeec963f0",
                "ec07b8822e888465659bd587493cf9d62e3ad0354531805f1f477dfbaca03394",
                "b43041594c3e95775b9c27418043b02e635453416e314b4ce63cdcb0b845e025",
                "74b2ead4470f956b9af222847945e75eb9beca84ea5a21f74f1d10f6e90c250e",
                "baedf5a2bf0b286502e247f877e981b5b5a4e63c31c73793e378fb1e0e35db30",
                "1fb693ff7c5d548986aa8aab734e2119d361cc5c157376dfe0d73ad96ec1cbc5",
                "b04cf8827861bb79733af7081e9410e939668f678cb9c8b32c7cb7cf3c1f27ba",
                "31cb7b7f165a550edcb996838c394989c88ce51fdd55a8fc554418bf05ddf205",
                "47a90f7635c1e005a1c755b0288c9586187819bbfaa5bdf098f794fbcc952a4f",
                "019f34319e742bbdd2ea6e95c58b592b2da7f6bd787e01ad1f838cdb89738b60",
                "5c29179150f595c911b3af0a66cb7554fd998d16acded0129363bd51383635a0",
                "f9b579b4fa56dc14918a70f9546ab65a504dd6c3ae71215e93052f2deff52d0b",
                "769f5f45d67654effc6eebb8f9e4cc9d44b4b886c80f3898a5f0f660d28aca31",
                "31517494e08a606a022f92ca364b2b09624a5308fa647ec3c97659acc652d068",
                "a85d6eb1e8b1bbd6929bdd94abdb7a593999b1589f360431af97745bb1b49eac",
                "b0bf28fb8667840bf50adfe7b2f98caaa7ff722b31c8569e5d747aa614bc0ce6",
                "4c407e9528fb4d0a847ba8b3a21266a53ee3d459df16c07b2005c74fcfe61e5c"):
            raise ValueError("unregistered load metrology")
    elif motor:
        if digest(Path(inputs["cases"])) != "2eab7e0078aaef6980d8e682390d81d53e5a89d98ed233ce2719b2b8e3b4f495":
            raise ValueError("invalid motor intervention")
    elif ROOT.name=="phase28":
        from .go2_gen2_brake_masks import registered
        if not optimized:
            raise ValueError("optimized brake comparison only")
        inputs.update(registered(ROOT))
    elif any(c.get("gen2_loaded_side") for c in records):
        from .go2_gen2_loaded_side import registered
        if not optimized:
            raise ValueError("optimized lateral study only")
        inputs.update(registered(ROOT))
    elif records and all(c.get("gen2_screen") for c in records):
        from .go2_gen2_screen import build, resolve
        parents = resolve(ROOT)
        if not optimized or records != build(ROOT/"plans/public.json", parents):
            raise ValueError("unregistered development screen")
        inputs.update(parents)
    elif any("credit_version" in c for c in records):
        from .go2_gen2_continue import registered
        if not optimized:
            raise ValueError("continuation requires the verified optimized engine")
        inputs["parent"] = str(registered(ROOT))
        extra += ("--parent","{parent}")
    elif records and all("train_block" in c for c in records):
        if not optimized or digest(Path(inputs["cases"])) not in (
                '92a0786fd08b90644062d63ed70e3e8b5d346772054725a9a7daa835854897f8',
                'a7ba8a9cac7f11b398fc3651c67caf90feba6ccc35c04aef17dd9f8e8a33f30d',
                'd75647dc80311b3eefcd63e72fcbc35aad8a285c5f7b33d32d7592d69a1abced',
                '7b075eee0fdb506a818fe98a29b82a6c1f3a97ddad3fd765c0c13bd49fa5e442',
                '8883934521400ae24d72bf28e4333a489d7557f6d6bd3d324d2020176ea08ded',
                '4ad7312c7fd4356067300c1b24404d53971fff206f41e3d7811a3d2a9395e284',
                '66aa0b797410d0a1133c829d1e07a09ae108a1c5a5081a9dca03f512f769514e',
                '1b6708e3b9094e51593fc1e0a7daf68f16b5d9e05eecb531870f0c046dc3dbbe',
                '3466a4c56df03bf80fe329ec5fe89069d4697b990f4815370723c59f2e096610'):
            raise ValueError("invalid gen2 training schedule")
    elif records and all(c.get("gen2_restart")=="stand" for c in records):
        if not optimized or digest(Path(inputs["cases"]))!="9672e78ce48d7a25fd9f2aaa8deaeeafa0c7e1b4e8b1a471a1fb8aa353e8dcfc":
            raise ValueError("unregistered full stop")
    elif records and all(c.get("gen2_route") for c in records):
        if not optimized or digest(Path(inputs["cases"])) not in (
                "f53eb105bf3da7e0442b50f1f725657459becbe714b4b75075b91ffb82a39b69",
                "d44f470daee3f37a25f5f377a30cf0072079f9e64470ee10f4d7359ec99f5c96",
                "200523ace94c6a90175cbbcf3091cfdbb811471c90dcfc3fbcfbd636305428ae",
                "6741b7d7163f03f7e4a4a43f9e0bb6e8537dae6047ce04d47ebfc16e774e8846"):
            raise ValueError("invalid D2 translation replay")
    elif records and all(c.get("gen2_first") for c in records):
        if not optimized or digest(Path(inputs["cases"])) not in (
                "7c7a1235ee64a0a2b459e5b8945c5bd7e014915522ab06b722927f25e39884c7",
                "b592841347ef5cb693deccc101341168cef4504662f72834adca460e3fafb411"):
            raise ValueError("invalid public factor diagnostic")
    elif records and all(c.get("gen2_stream") for c in records):
        if not optimized or digest(Path(inputs["cases"])) not in (
                "7522b761284470640b27e09367cc5b3296d8245b9996a6171d2f52e6dd466dbb",
                "dad538544b2a32a065860036e15d65c6b96c1fb2d690422c716024a65d4a9d9d",
                "1949215b94263629580ab84ec757000c73f15caa0ee23c5aeac9e5b87e175f1a"):
            raise ValueError("invalid DDS replay plan")
    elif any("gen2_walk_support" in c for c in records):
        if not optimized or digest(Path(inputs["cases"])) != "d4ae1af5983b5675ffeb29f375be6460876ca54657aca7b82811b162b0538b56":
            raise ValueError("unregistered walk support experiment")
    elif records and all(c.get("gen2_ideal") for c in records):
        if not optimized or digest(Path(inputs["cases"])) not in (
                "a484c39da64c1d3826eb6ca7bc121ea153b9273a68595062351a751e0fe559cc",
                "58aec8de273de45f145d16a657f7626f6b478bdd4dffc596ecafdabc6854bc9b"):
            raise ValueError("invalid ideal arm baseline")
    elif not motion_probes:
        if digest(Path(inputs["cases"])) != "fa8c0e824d64893d34be2fe8bfb158029899cfa9bfc741873311b09638100e95":
            raise ValueError("invalid D2 reference")
    name = "motor" if motor else ("arm" if motion_probes else "d2")
    if replay:
        name = "replay"
    stage = Stage(name, "workbench.research.experiments.go2_gen2_run",
                  ("--model","{model}","--source","{research}","--config","{sim_yaml}",
                   "--plan","{cases}","--output","{run}/trials",*extra), role="sim", gpu=True,
                  # The 224-rollout panel exceeded 30 min during a shared GPU1 run.
                  # Only extend the wall clock budget. Physics and trial horizons stay fixed.
                  timeout_s=4200 if len(records) >= 224 else 1800,
                  inputs=tuple(inputs), writes=("trials",), runtime_sources=("sim_source","protocol_source"))
    yield Plan("optimized" if optimized else "reference", "walking", {"probe":name + " acquisition only", "optimized":optimized}, inputs, {}, [stage], "trials/receipt.json")


def watch_space(path, done):
    while not done.is_set():
        with (path/"space.jsonl").open("a") as out:
            print(json.dumps(dict(time=time.time(), free=shutil.disk_usage(path).free)),file=out)
        done.wait(45)


def paired():
    if not any(c.get("gen2_static") or c.get("gen2_first") or c.get("gen2_stream") or c.get("gen2_replay") or c.get("gen2_ideal") for c in json.loads((ROOT/"plans/d2.json").read_text())):
        yield from motion(False)
    yield from motion(True)


def chain(prefix, root, gpu, jobs):
    root.mkdir(parents=True, exist_ok=True)
    with (root.parent / "go2-gen2-gpu1.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        actual = subprocess.check_output(["nvidia-smi","-i","1","--query-gpu=uuid",
                                          "--format=csv,noheader"], text=True).strip()
        if actual != gpu:
            raise RuntimeError("GPU1 identity mismatch")
        previous = None
        for plan in jobs:
            path = root / plan.name
            state = dict(job=plan.name, pid=os.getpid(), previous=previous, gpu=gpu,
                         started=time.time(), free=shutil.disk_usage(root).free)
            write_json(root/"state.json", state)
            if not path.exists():
                if state["free"] < 5*2**30:
                    raise RuntimeError("less than 4 GiB reserve plus 1 GiB probe budget")
                done = threading.Event()
                monitor = threading.Thread(target=watch_space,args=(root,done),daemon=True)
                monitor.start()
                try:
                    run(plan, path, ComposeExecutor(prefix, "test", gpu=gpu))
                finally:
                    done.set()
                    monitor.join()
            if json.loads((path/"plan.json").read_text()) != json.loads(json.dumps(plan.document())):
                raise RuntimeError("existing plan differs")
            report = verify(path)
            manifest = json.loads((path/"manifest.json").read_text())
            result = path/"work"/plan.result
            if not (manifest["complete"] and manifest["accepted"] and report["accepted"]):
                raise RuntimeError(manifest.get("error", "probe failed"))
            previous = dict(job=plan.name, manifest=digest(path/"manifest.json"), result=digest(result))
            write_json(root/"state.json", dict(state, verified=previous, finished=time.time(),
                                                free_after=shutil.disk_usage(root).free))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prefix", type=Path)
    parser.add_argument("root", type=Path)
    parser.add_argument("gpu")
    args = parser.parse_args()
    if (ROOT/"plans/public.json").exists() and not (ROOT/"plans/d2.json").exists():
        from .go2_gen2_screen import build, resolve
        write_json(ROOT/"plans/d2.json", build(ROOT/"plans/public.json", resolve(ROOT)))
    chain(args.prefix, args.root, args.gpu, paired() if (ROOT/"plans/d2.json").is_file() else probes())
