# Experimental reconstructed-cylinder hug

## Upper ZED Mini assembly, stationary Sim only

`upper-179.npz` contains a single `commands` array (2206 × 4, float64,
metres and radians, 10 ms). Reproduce it with `upper_179_commands()` in
`workbench/research/debug/hug_camera_mount.py`. It blends from Home into
the reversed wrap, settles at +90°, lifts to +180° and holds for six seconds.
Pilot checks the command digest, model and physics profile before playback.
The original anchors and physical Robot commands remain separate.

## Original anchors

Three phase-aligned D100 C-hug command paths from
`hug-linear200-interpolation-v2-20261114`; this is not a neural-weight blend.
`manifest.json` pins the paths and the exact data-free mapper kernel. Node.js is
included in Pilot images to execute that kernel. Runtime never imports workbench.
Commands are linear metres, roll radians, and per-node bend radians. Displayed
q3/q4 are total bends (five times the per-node angle). The exported triangle is
specific to this robot and nominal Home. No extrapolation or diameter fallback.

In Visual Servoing choose **100 mm cylinder preset**, then **Place object**.
Scan/reconstruct the physical Sim cylinder. Do not apply the reconstruction as
an additional fixed collision mesh over the original cylinder. Return the arm
to Home, then choose **Prepare reconstructed hug**, review the fitted diameter,
solver XY and weights, and **Execute reconstructed hug**. Stop uses the existing
trajectory cancellation. Preparing never moves the arm or silently connects a
non-Home start. Changing the scene/base requires a fresh scan/plan.

The cylinder OBJ is 100 mm diameter and 1.1 m tall. Its Sim instance is dynamic,
with nominal density for 0.3 kg and friction 0.01. The manifest's required physics
profile must match Sim before execution. The direct reconstructed-hug adapter
retains its feedback-paced trajectory executor. The mobile task instead uses
Sim-time command replay and independent physical hold evaluation. Wall-clock
duration can therefore differ from simulation time. Completion of a command
trajectory alone never proves a loaded grasp.

The command path holds its last value up to the 20-second episode deadline.
The mobile parent stops remaining samples when a fresh current-tick result
verifies a complete five-second loaded hold. Actual free-body PyMPC fixture
replays passed the three anchors and one selected interior placement on
2026-11-15; full mobile RGB-D/DDS acceptance remains separate.
This package remains explicitly `sim-experimental`: sampled study results are
not a certificate for the entire triangle or for reconstructed-geometry errors.

The current model contract targets the new1111 ZED Mini assembly. The NPZ
retains every original waypoint. Timing is extended at the common 100 Hz tick
by inserting linear midpoints in the same intervals across all three anchors.
Each 120 mm linear motion uses 240 motor degrees with the 2°/mm calibration.
Placement uses solver XY relative to the current robot's node0. The historical
`object_xyz_m` in each anchor describes its training fixture.
GPU2 replay on 2026-11-26 reached a five-second loaded hold for the three
anchors and one interior point (weights 0.15, 0.35, 0.50), both at the current
node0-based placement and 13 mm farther back. Fixed-open anchor 0 also passed
in both placements. These tests started from settled Home with a free base.

The retimed anchors completed a 5.00 s loaded hold each on GPU2 from settled
Home on 2026-11-29. Maximum slip during the hold in anchor order was 8.98,
4.31 and 0.40 mm. This run covered the three vertices.

The 4.5 kg upper assembly, including its 2.3329 kg plate, was tested with the same NPZ on GPU2 on 2026-11-30. All three anchors held for 5.00 s, with maximum slip of 2.84, 5.84 and 0.36 mm in anchor order.
