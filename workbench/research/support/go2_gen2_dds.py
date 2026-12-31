"""CPU-only, isolated in the registered Sim bench. No robot role or external interfaces."""
from pathlib import Path
import sys
from workbench.tools.bench.catalog import Plan, Stage, ROOT
from workbench.tools.bench.compose import ComposeExecutor
from workbench.tools.bench.runner import run, verify


def plan():
    paths = {r+"_source":str(ROOT/"payload/runtime/docker"/r/"app") for r in ("sim","pilot","ui")}
    paths["protocol_source"] = str(ROOT/"payload/runtime/common/protocol")
    stage = Stage("dds", "workbench.research.experiments.go2_gen2_dds",
                  ("{run}/dds","{ui_source}","{pilot_source}"), role="sim",
                  inputs=tuple(paths), writes=("dds",), runtime_sources=("sim_source","protocol_source"),
                  timeout_s=100)
    return Plan("dds","walking",{"probe":"isolated RMW, no physics"},paths,{},[stage],"dds/result.json")


if __name__=="__main__":
    prefix, out = map(Path,sys.argv[1:])
    if out.exists():
        raise FileExistsError(out)
    run(plan(),out,ComposeExecutor(prefix,"test",gpu=None))
    if not verify(out)["accepted"]:
        raise RuntimeError("DDS probe incomplete")
