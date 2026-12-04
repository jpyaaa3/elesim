# Current-arm retraining on Linux CUDA

## Current run — 2026-11-05, physical GPU 0

Server: `ssh -p 2222 hckang@147.47.191.80`, Conda `elesim-rl`.
The existing dirty checkout `~/elesim` is preserved. The recorded source snapshot
is `~/elesim-runs/wrap-representative-20261105/source`.

One fresh common policy trains on 78 representative angle candidates (156
conditions with both Roll mirrors). Validation has 50/100 candidates/conditions;
the final test has 100/200. The supervisor selects a checkpoint using validation
only, then evaluates that checkpoint on test, starting from Home.

The full run uses 256 environments and 1500 iterations, stamp `gpu0-20261105`.
Supervisor PID at launch: 1912305. CUDA is pinned to GPU 0's UUID. Three smoke
iterations finished at roughly 207 seconds/iteration; allow about 86 hours for
training at this rate, plus evaluation. Convergence is not established.

On the server:

```bash
cd ~/elesim-runs/wrap-representative-20261105/source
cat workbench/evidence/generated/wrap_representative/gpu0-20261105/status.json
tail -f workbench/evidence/generated/wrap_representative/gpu0-20261105/train.log
```

Checkpoints: `var/rl/sim/wrap_representative/stage3_gpu0-20261105/`.
Validation/test reports appear beside `status.json` after training finishes.
The launch/source archive records are one directory above `source`.

For a later **fresh** run, use a new stamp (the supervisor chooses its own
source paths for child processes):

```bash
conda activate elesim-rl
python -m workbench.research.experiments.train_representative \
  --gpu 0 --stamp NEW_STAMP --n-envs 256 --iterations 1500
```

## Historical 2026-10-20 configuration — GPU 2

The following describes the old run, not the current training setup.

This overlay uses the repository's current ZED Mini assembly and derives
joint limits from the canonical Sim configuration. GO2's base is fixed and
its leg pose is held; Raibert/JAX locomotion is not involved. Existing reward,
object placement and approach curriculum settings remain inherited from the
RL defaults and still need task validation with the changed arm.

The run starts from new weights (`train.resume` is empty) and writes under
`var/rl/sim/wrap_grasp_current_arm/`. Existing runs are preserved. Supply a
new stamp for each invocation. This local overlay must be copied to the
Linux checkout before using it; it is intentionally ignored by Git.

After verifying the server's source revision, CUDA environment and selected
GPU, run a short PPO startup check first:

```bash
ssh -p 2222 hckang@147.47.191.80
cd ~/elesim
conda activate elesim-rl
CUDA_VISIBLE_DEVICES=2 python -m elesim_sim.rl.train \
  --overlay local/rl-retrain/current-arm.yaml \
  --set runtime.n_envs=4 \
  --iterations 2 \
  --stamp gpu-smoke-20261020
```

The 256-environment setting is the existing default, not a measured capacity
for the target GPU. Choose the final count after the CUDA/contact check.
The production run uses the same overlay and a separate stamp, without
`--resume`.

That historical run used physical GPU 2 (RTX A6000, 48 GiB), with
`CUDA_VISIBLE_DEVICES=2`. The current run uses GPU 0. CUDA
renumbers the selected GPU to device 0 inside the process; this is expected.
For offscreen image/video validation also set `PYOPENGL_PLATFORM=egl` and
`EGL_DEVICE_ID=2`, since EGL device selection is separate from CUDA visibility.

The fresh Stage 1 production run was launched on 2026-10-20 with 256
environments and 1500 iterations, stamp `gpu2-20261020`. Its launch record
stores the command, PID and GPU UUID under
`var/rl/sim/wrap_grasp_current_arm/gpu2-20261020.launch.json`. Inspect progress
on the server with:

```bash
tail -f ~/elesim/var/rl/sim/wrap_grasp_current_arm/gpu2-20261020.log
```

Checkpoints go to
`var/rl/sim/wrap_grasp_current_arm/stage1_gpu2-20261020/`.

Local checks completed on 2026-10-20:

- Mechanism and RL limits agree: Linear [-0.172666667, 0] m, Roll +/-90 deg,
  and Bend +/-36 deg per node, command direction [1, 1, 1, -1].
- Limits, initial approach path, overrides and deployment tests: 45 passed.
- One CPU environment: three reset/zero-action-step pairs completed with
  finite observations/rewards and no immediate termination.

These checks do not establish learning convergence, contact stability at
large environment counts, or the final policy's task success. Linux CUDA
4-env PPO completed two iterations (9 ended episodes, 4 lift successes).
The near-wrap pose was also rendered on GPU 2: 272 degrees coverage, eight
object contacts, and no arm/floor, arm/GO2 or arm/self contacts at that pose.
The rendering places the object after positioning the arm, so it verifies a
static pose rather than the full approach. Long training is running; this
does not establish convergence or success starting from Home.
