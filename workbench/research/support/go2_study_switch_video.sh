#!/bin/bash
# Wait for the paired audit. Never substitute the unlearned CR01 motion.
set -euo pipefail
root=workbench/evidence/generated/go2-robust-1216g1
model=local/go2-1216-audit/payload/data/models/assemblies/zed-mini
exec 8>"$root/checks/switch-video.lock"
flock -n 8 || exit 31
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 LP_NUM_THREADS=4
export PYTHONPATH="$PWD/payload/runtime/docker/sim/app:$PWD/payload/runtime/common/protocol:$PWD"
until grep -q '^REPLAYED cr02 ' "$root/logs/cr02-collect.log"; do
    [[ ! -f "$root/logs/cr02-collect.rc" ]] || exit 32
    sleep 30
done
out="$root/video/go2-continuous.mp4"
[[ ! -e "$out" ]]
python3 -m workbench.research.analysis.go2_robust_walk_movie "$root" "$model" "$out" --continuous
python3 - "$out" <<'PY'
import json,sys,subprocess
from pathlib import Path
file = Path(sys.argv[1])
one, = json.loads(file.with_suffix(".json").read_text())
stream, = json.loads(subprocess.check_output(["ffprobe","-v","error","-count_frames","-show_streams",
                                             "-of","json",str(file)]))["streams"]
if int(stream["nb_read_frames"]) != one["frames"] or stream["r_frame_rate"] != "25/1":
    raise ValueError("wrong real-time frame count")
print(one)
PY
