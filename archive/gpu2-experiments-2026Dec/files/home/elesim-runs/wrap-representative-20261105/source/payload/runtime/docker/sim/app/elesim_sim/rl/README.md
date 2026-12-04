# Wrap-grasp reinforcement learning

Trains a 4-DoF continuum arm on a GO2 quadruped to wrap and lift an upright
cylinder, in Genesis, with PPO from `rsl_rl`.

## S/C contact curriculum (2026-11-04)

The current defaults use the packaged `configs/hugmap_goals.json`, derived
from `tt.json` (source SHA-256 and model geometry hashes are recorded in the
file). It contains 5,668 stored terminal solutions: 5,334 S and 334 C. These
are static planar contact candidates; they do not certify an approach, an
actuator force margin, or a successful roll lift. The source excludes Go2 and
the plate; the RL scene's physical collision checks still apply to them.

Stage 1 uses one deterministic S candidate at 100 mm diameter, ranked by
`mu_min + proximal_bend_weight * abs(seg1_deg)` to avoid selecting the first
rung by friction score alone. Stage 2 samples placements with an 80/20 S/C
mixture where both types exist. Stage 3 also samples the built diameter set.
Sampling happens by diameter and shape, not by multiplying a row by the
reader's repeated circle-theta layers. The original pose-range advance/retreat
rule remains: successful lifts move the start window towards Home.

Map angles are section totals and become per-node waypoints by division by
five. Map positions are translated from housing centre to node0 and transformed
using the bundle URDF's mount, Linear and Roll. The reader's mirrored display
is not a runtime coordinate transform. The scalar Linear choice moves the
object's mapped placement together with the arm base. A changed source
geometry hash or a built radius with no eligible map rows is rejected.

The reward uses **simultaneous, force-bearing opposing contacts on different
node/gripper links**. Contact points are reduced per link and scored by their
planar friction-cone margin about the cylinder's current axis. This is shaping,
not a lift verdict. Only the latest substep supplies the pair; contacts made
on opposite sides at different times cannot manufacture a grasp. Signed
quality progress cannot accumulate reward by repeatedly touching and releasing.
Contact positions and candidate goals are not added to actor observations.
The `told` object pose is the per-environment sampled nominal placement, not
the original single C-wrap placement.

Default weights are `contact_progress=2`, `approach_shaping=.5`,
`unsupported_lift=-3`, `failed_lift=-5`, `success=10`; coverage/enclosure
shaping and the wrap-angle shallow-lift penalty are zero. Coverage is still
logged and can be explicitly re-enabled for legacy comparisons. An unsuccessful
scripted lift now ends the episode immediately instead of idling until timeout.
The actual clearance, contact, retention and collision success checks are
unchanged. All three stages still use the physical lift criterion.

Start a **new run**, using an existing validated training environment:

```bash
python -m elesim_sim.rl.train --stamp sc-contact-s1
python -m elesim_sim.rl.train --resume <stage-1-checkpoint> \
  --set curriculum.stage=2 --stamp sc-contact-s2
python -m elesim_sim.rl.train --resume <stage-2-checkpoint> \
  --set curriculum.stage=3 --stamp sc-contact-s3
```

Do not count reverse-curriculum starts as Home deployment success; evaluation
continues to freeze starts at Home and can pin independent object placements.
To select the historical single C-path reset, set
`--set start_pose.hugmap.enable=false`. This changes reset sampling only; reward
weights must also be restored explicitly for an old-objective comparison.
The prose and measurements below describe historical C-wrap runs where noted.

The November 4–5 clips and sweeps used excessively soft collision constraints:
the arm penetrated the cylinder by 36 mm at mu=2 and 71 mm at mu=5. Those lift
and friction results cannot establish S-wrap feasibility or failure. Visual
and collision meshes both overlapped; this was a physical contact error.

The RL scene now uses `scene.friction_cone=elliptic`,
`scene.constraint_timeconst=null` (the stable timestep floor), and
`scene.contact_impedance=[0.99,0.999]`. Joint gains, model geometry, object mass
and friction coefficients are unchanged. The same scripted Seg2-preload/Roll
test stays below 1 mm arm-object depth locally; it still does not lift this
fixed seed. The physics regression checks actual contacts, visual mesh overlap
and solver divergence at mu=2 and 5. Logs include `contact/max_penetration_m`,
and the diagnostic recording displays arm-object depth.

Verification uses Genesis **1.4.1 CPU**, not the pinned Linux 1.4.5 CUDA runtime.
Neither a solvable first curriculum rung nor a trained lift policy is yet
demonstrated. No trained checkpoint or deployed policy was changed.

## What this needs, and what it does not

**No ROS.** The RL stack imports `elesim_sim.config` and `elesim_protocol.messages`,
both of which are plain Python — `elesim_protocol` keeps its ROS imports lazy.
Verified: importing `elesim_sim.rl.train` pulls in no `rclpy`, no
`elesim_interfaces`. A training box needs none of the DDS runtime.

**No Docker.** `elesim-up` and the container images are for the distributed
application. Training runs directly against the Python packages.

## Ubuntu + CUDA setup

```bash
git clone https://github.com/jpyaaa3/elesim.git
cd elesim

conda create -n elesim-rl -y python=3.11
conda activate elesim-rl

# Preserve the runtime's NumPy and Torch constraints in this separate environment.
python -m pip install -r payload/runtime/docker/sim/requirements.lock
python -m pip install --no-deps -e payload/runtime/common/protocol -e payload/runtime/docker/sim/app
python -m pip install -c payload/runtime/docker/sim/requirements.lock -e 'payload/runtime/docker/sim/app[rl]'
```

Check the backend resolves to CUDA before starting a long run:

```bash
python -c "
import elesim_sim.rl, torch
print('cuda', torch.cuda.is_available(), torch.version.cuda)
print('device', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu')"
```

`runtime.backend: gpu` maps to CUDA on Linux and Metal on macOS, and
`runtime.torch_device: auto` prefers CUDA, then MPS, then CPU. Neither needs
changing between the two.

### Import order

`elesim_sim/rl/__init__.py` imports numpy before anything else. On conda +
pip installs there are several copies of `libomp`, and importing `torch` first
trips OpenMP's duplicate-runtime guard. Entry points import the package before
torch for that reason; keep it that way rather than reaching for
`KMP_DUPLICATE_LIB_OK`.

## Training

```bash
python -m elesim_sim.rl.train \
  --set runtime.n_envs=4096 \
  --set curriculum.stage=1 \
  --set train.save_interval=10 \
  --stamp run1
```

Runs land in `var/rl/sim/<experiment_name>/stage<N>_<stamp>/`. Run directories are
exclusive: reusing a `--stamp` fails before simulator construction. Give each
run its own stamp, including when resuming.

```bash
tensorboard --logdir var/rl/sim/wrap_grasp --port 6006
pgrep -fl elesim_sim.rl.train        # confirm exactly one run is going
```

Resume from a checkpoint:

```bash
python -m elesim_sim.rl.train --resume var/rl/sim/wrap_grasp/stage1_run1/model_200.pt --stamp run2
```

Checkpoint paths may be absolute (or relative to the directory where the
command is run), so existing runs on another volume can be resumed, evaluated,
or exported without copying them. Checkpoints are read-only inputs. Evaluation
cleans its temporary logger directory on completion (and on process exit), and
export refuses to overwrite an existing `policy.pt`, `policy.npz`, or
`interface.json` unless `--overwrite` is explicitly supplied.

### Environment count

Pick it against the failure mode, not the GPU's memory. The wrap scene's
ceiling is set by the constraint solver, and it is much lower with contact live
than without: a contact-free scene benchmarked fine at 4096 environments on an
M4, while 5324 failed on Jacobian size and contact-heavy rollouts diverged at
1024. Start lower than the memory would allow and raise it once a run survives
past the point where the policy starts pressing on the object.

### Curriculum

One switch; the stage sets the randomisation flags and the success criterion.

| stage | object pose | object radius | approach shaping |
|---|---|---|---|
| 1 | fixed | fixed | on |
| 2 | randomised | fixed | off |
| 3 | randomised | randomised | off |

```bash
python -m elesim_sim.rl.train --set curriculum.stage=2 --resume <stage-1 checkpoint> --stamp s2
```

Success is the lift test's retention check on every stage. The geometric gate
(`success.criterion: geometric`) exists and the spec allows it early, but it
makes a poor objective: it rewards a pose rather than a behaviour — a measured
pose reached 250 deg of wrap with zero object contacts — and at any threshold
at or below 180 deg it is provably not a grasp, because the escape opening is
then at least the object's own diameter.

## Running eval beside a training job

Pin each process to its own GPU with `CUDA_VISIBLE_DEVICES`.  Within a process
the selected device is renumbered to 0, and nothing here hardcodes a device
index, so both torch and Genesis follow it:

```bash
# GPU 0: training
CUDA_VISIBLE_DEVICES=0 python -m elesim_sim.rl.train \
  --set runtime.n_envs=4096 --stamp run1

# GPU 1: evaluation against a checkpoint the training run has written
CUDA_VISIBLE_DEVICES=1 PYOPENGL_PLATFORM=egl python -m elesim_sim.rl.eval \
  --checkpoint var/rl/sim/wrap_grasp/stage1_run1/model_200.pt \
  --set runtime.n_envs=512 \
  --episodes 20 --render 40 \
  --out var/rl/sim/eval/it200.md \
  --video-out var/rl/sim/eval/it200.mp4
```

Evaluate a *checkpoint file*, never the live run: the two processes share
nothing, and checkpoints are complete on write.

### Headless rendering

A training server has no display, so pyrender must go through EGL.
`rl/headless_gl.py` sets `PYOPENGL_PLATFORM=egl` automatically when there is no
`DISPLAY` and the platform is not macOS -- macOS has no EGL and forcing it there
breaks the import.  An existing value is always respected, so set
`PYOPENGL_PLATFORM=osmesa` instead if the driver has no EGL.

Rendering needs a GL-capable driver on the device.  If the eval GPU is in
compute-only mode, run eval with `--render 0` and render separately where a
driver is available.

## Evaluation and export

```bash
python -m elesim_sim.rl.eval --checkpoint <ckpt> --episodes 20 \
  --render 40 --render-every 4 --render-episodes 3
python -m elesim_sim.rl.export_traj --checkpoint <ckpt> --count 20
```

Eval conditions are **offsets** from the configured object centre, and the
support post moves with the object.  Absolute coordinates silently decouple
from `support.center_xy`: a grid of x = 0.24/0.28/0.32 against a support at
x = 0.5 hung the cylinder 0.18 m off its post, so it fell on the first macro
step and all 13824 episodes scored `topple` -- a result about gravity, not the
policy.  A whole column of one failure mode, with `phi_max` equal to
`phi_mean`, means every env terminated on step one; read that as a setup fault
rather than a finding.

Video frames are sampled per physics *substep*, not per macro step.  A macro
step covers `substeps * dt` of simulated time -- 0.4 s at the defaults -- so one
frame per macro step turns a 15-step episode into 15 frames, and the arm's
motion between waypoints is not in the recording at all.  `--render-every N`
sets the substep stride and the output fps defaults to real time for it;
`--render-episodes` keeps recording across resets so an early termination still
leaves something watchable.

`eval` reports success per condition with failures split into
`collision`, `topple`, `retention`, `no_wrap`, `no_reach`, and `simulation_error`, because a single
success rate cannot separate "the arm never arrived" from "it wrapped and then
dropped it", and those call for different fixes.

When collisions dominate, the report adds a second table splitting them by
body -- `support`, `go2`, `self`, `floor` -- because "collision" on its own
cannot say whether the arm is running into the object's stand, the quadruped it
is mounted on, or itself, and those need different fixes.

`export_traj` writes the per-macro-step 4-DoF waypoints for open-loop replay.
Trajectory columns carry commands only; simulator-only quantities go in a
separate diagnostics block. Two things the JSON states explicitly:

- `theta1`/`theta2` are **per-node** angles. A segment's total is `n_seg` times
  the value; reading them as segment totals over-bends by 5x on hardware.
- the beta residual parameters are placeholders, not hardware identification,
  so replay fidelity on the real arm is unverified.

## Measurement tools

```bash
python -m elesim_sim.rl.benchmark                      # T1 step rate
python -m elesim_sim.rl.workspace_probe --placement-search
python -m elesim_sim.rl.render_scene --tag check --place-object-after
python -m elesim_sim.rl.diagnose_nan --checkpoint <ckpt>
```

`render_scene` records the geometry before policy evaluation.
`--place-object-after` separates whether a pose encloses the object from whether
the arm can reach that pose without sweeping it away.

## Representative-angle common policy and held-out evaluation

The `representative.yaml` overlay trains one policy across section-angle
representatives from the packaged, CAD-checked `tt.json` table. The two-band
arc/terminal-rail analysis in `12.pdf` motivates covering both C/S families and
angle extremes; its approximate inverse is not used to invent new CAD poses.
The paper's newer full `map.json` was not supplied. Static candidates are reset
seeds, not proof that an approach or lift succeeds.

For each built diameter, deterministic farthest-point selection covers
`(seg1_total/180, seg2_total/180)`. Remaining groups are shuffled with seed
20261105 for validation/test. A placement's alternative solutions, identical
angle pairs, and both +/-90-degree Roll mirrors remain in one partition.
There are 78 train, 50 validation and 100 test base candidates across diameters
90, 100, 120, 140, 160, 180 and 200 mm: 156/100/200 conditions with mirrors.
The scarce 200 mm set reserves 6/2/4 candidates. Unselected rows are unused.

Run from the repository root on the Linux GPU host:

```bash
conda activate elesim-rl
python -m elesim_sim.rl.goal_dataset \
  --overlay payload/runtime/docker/sim/app/elesim_sim/rl/configs/representative.yaml \
  --out local/rl-retrain/representative-split.json
python -m workbench.research.experiments.train_representative \
  --gpu 0 --stamp gpu0-20261105 --n-envs 256 --iterations 1500
```

Split preparation refuses to overwrite a manifest. The experiment restricts
CUDA to **physical GPU 0**, trains fresh, evaluates three spaced checkpoints
on validation, and tests only the validation-selected checkpoint. Evaluation
starts at Home, with the reverse curriculum frozen, eight episodes per
condition. `model_best.pt` still means best *training* rate; it is not the
held-out selection. Reports identify each candidate, total angles and Roll.
`--start-at goal` in `goal_eval` is an explicitly labeled diagnostic and is not
an end-to-end task success rate.

The split digest and source table/mechanism filters are verified when loading;
every run saves `goal_split.json`. Terminal contacts and retention failures are
recorded before auto-reset so completed episodes are not evaluated using the
next episode's state. Full source snapshots additionally carry file SHA-256
records in `source-manifest.json` and training metadata.
`contact/max_arm_object_penetration_m` separates target penetration from
all-contact depth, which also includes the fixed quadruped against the floor.

Experiment logs/status and validation/test reports are under
`workbench/evidence/generated/wrap_representative/<stamp>/`. Checkpoints are
under `var/rl/sim/wrap_representative/stage3_<stamp>/`.

## Where the mechanism's numbers come from

`rl/app_config.py` reads joint ranges, the u-space mapping, the quadruped's
spawn height and the UI pose presets from `payload/config/sim/config.yaml`. Config
fields left `null` take the application's value.

This is not incidental. Every one of those values was hand-copied at first and
every one was wrong — a bend-axis sign that folded the arm through the trunk, a
command direction that turned the S-shaped Home preset into a C, a roll range of
+/-180 deg against a real +/-90, and a spawn height taken from a stale document
and then "corrected" to a schema default while the app config had the original
right. None of them look wrong in the RL config alone. They only show up against
the mechanism, so the mechanism is the source of truth.

## Known state

- Training reaches the point where the policy presses the arm onto the object
  and then hit `INVALID_FORCE_NAN` six times running. Arm link inertias were
  6.7x to 88x their geometry, which is the most likely cause and has been
  corrected; whether that clears it is **unverified** — the run was stopped at
  iteration 11, before the range where it used to fail.
- Gate G3, the fixed-pose overfit sanity check, has no result yet.
- Geometry-derived inertia assumes uniform density and is a floor for parts
  housing motors or gearing.
