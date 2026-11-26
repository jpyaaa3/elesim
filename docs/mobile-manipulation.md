# Mobile observation and C-hug

The experimental workflow targets one stationary upright 100 mm cylinder on a
flat Sim floor. The operator starts at measured Home with virtual torque ON and
open claws. The configured operator Home offsets are accepted for the initial
view. SEE scanning selects camera goals jointly over planar base and arm motion.
Transport to the grasp placement checks every arm segment back to the policy's
canonical Home. The local task starts after a first target detection.

In Visual Servoing, place `cylinder_100mm.obj`; its red physical representation
matches the installed single-instance HSV profile. Selecting it hides the legacy
red calibration sphere so the detector sees one task target. Open Action and use
**Plan mobile task**, then **Start mobile task**. Planning performs preflight;
start authorizes the automatic observation/placement/scan/hug sequence. Stop
workflow cancels the parent and stops its base/arm child. Plan and Start
require the viewer and control endpoint to match the same running Sim boot.
Execution requires that boot's motion lease.

The D100 Sim workflow assumes a level floor inside its bounded local map.
Unmeasured floor inside that window supplies walking support. Measured obstacles
still block the swept footprint, and arm collision certificates remain required.
Flat-floor planning rejects footprints outside the map window and keeps
searching within it. Dedicated floor camera views are reserved for the
measured-floor mode.

The final grasp and moving SEE approaches use measured braking and planted
trim. Measured lateral offset and velocity steer the walk toward the final
path before it brakes. Pilot brakes using a 20 mm allowance plus up to 25 mm based on velocity
along the approach. It also brakes when the swept footprint is blocked
along the next 0.30 s of measured planar velocity. At brake entry the Go2
JAX MPPI controller discards the propulsive warm start, solves for zero
velocity on the current support, finishes any swing and waits for loaded support
before switching to leg position control. Small strides use less swing
clearance on the flat floor. At requested planar speeds up to 0.12 m/s,
Sim delays the next liftoff when measured speed exceeds both 0.125 m/s
and twice the request. The existing support recovery slows the body
before the next step. Sim confirms the actual body posture and
support before reporting stand. It may make one planted leveling correction.
Pilot checks the sweep before issuing any further correction. If the
settled error exceeds 45 mm or 0.085 rad, one short, swept-checked walking
correction may establish a new stance before trim. The measured stance itself
must remain clear and stationary until handoff. Losing stand during trim
aborts the motion. After a quiet, supported park, Sim holds the measured
body pose through bounded leg inverse kinematics. The small pose corrections
use all four measured contacts and stop on new base intent. They leave the
measured body and solver-coordinate limits for hug playback in force.

## Execution

1. Acquire stationary RGB-D; use a finite arm-search budget if absent. A known
   D100 prior may localize a partial first view for observation planning only.
2. Start one SEE acquisition session at the measured pose. Accepted target
   frames in a common world frame produce frontier camera proposals. Solve each
   next view over base X/Y/yaw and the four arm coordinates. A fixed-base solution
   competes with coupled solutions on visible frontiers per nominal travel and
   Home-return time. Each local step bounds translation to +/-250 mm per world
   axis and yaw to +/-30 degrees relative to the measured base. These are local
   optimization bounds. Intermediate poses along each optimized base/arm proposal
   are also candidates when an endpoint loses the target from view. Each candidate
   still requires the same field-of-view, visibility and motion certificates.
   When framing eliminates candidates, a bounded second pass includes the
   observed region's extents in the camera objective and uses the same checks.
   The bounded certification budget includes fixed and moving candidates, whose
   results compete on the same objective. This workflow bypasses the former
   object-centred ring.
3. Check self-collision along the joint segment and project a conservative union
   of all intermediate arm shapes plus body/leg envelope onto the measured floor.
   Joint-motion bounds enclose the gaps between sampled shapes and include joint
   tracking uncertainty. Every base path segment checks this entire footprint against floor support
   and measured obstacles, allowing base and arm to progress concurrently at their
   measured-feedback rates. Their targets share one latest-only motion sample.
   Mobile view planning reserves a 25 mm body-height change and a 6-degree
   attitude change based on D100 walking observations. Live floor checks
   enlarge the projection for actual measured deviations and record the
   footprint and unsafe cells when the current stance fails the sweep check.
   Missing unblocked floor requests an actual bounded downward look inside the
   same scan session. These looks share `search_limit` with later grasp mapping.
4. Stop, level and settle before each RGB-D capture. Mobile LiveScan uses the
   same source-matched arm/body history as mobile motion. A fresh coherent
   pair remains usable while the latest unmatched sample waits for its peer.
   Capture-time body feedback supplies the arm-base transform and the pose
   used to exclude Go2 from the map. The original stationary capture
   guard applies relative to the newly reached view. Accepted frames remain in
   one ScanMap across base moves. Fixed-base shared bend-offset fitting is
   disabled for mobile sessions. Measured per-frame transforms and overlap
   registration supply placement. Recompute the next whole-body view after each
   observation. The default is `scan_view_policy: see`. Exhausted/infeasible SEE
   proposals can use a certified fixed-base information view in the same session.
   With `information`, the existing coarse observation-placement workflow remains
   available. Standalone Object Scan retains its stationary-base contract.

   General-object reconstruction first ranks fixed-base and mobile views against
   height bands of the measured surface. It prefers new viewing directions and
   room in the image beyond a clipped edge, relative to estimated travel time.
   Only shortlisted trajectories receive continuous collision checks. The ranking
   is updated after each accepted capture. Scan artifacts record selection,
   relocation, settling and fusion times along with each capture's new voxels.
   Measured samples and predicted geometry remain separate in the scene bundle.
   If the live sweep intersects a blocked cell, Pilot sends zero base velocity
   and holds the last admitted joint target. With at least two accepted
   observations the general scan can publish a partial reconstruction with
   `mobile_sweep_blocked` and the original capture provenance.
5. Fit the axis and diameter from **observed** points from at least two
   registered views. Accepted scan frames with source-matched, capture-time
   body feedback contribute measured floor and obstacle evidence to the same
   local map. Fresh fused observations with two mapped views go directly to
   grasp planning. The existing reacquisition step covers stale observations
   or insufficient floor feedback. The fit retains the latest fused view's
   timestamp and captured body pose through completion. Generated points stay
   in the scene artifact. The parent waits for the scan worker and motion hold
   to finish before consuming the result or starting another scan.
6. Sample the analytic q triangle, forward-project to XY and reject sampled
   neighbourhoods that leave its supported branch. For each surviving relative
   placement, derive body yaw/position candidates and check local paths.
   Check straight approaches at 15-degree yaw intervals first. If none pass,
   try the intervening headings before searching for detours. The solver
   samples a finer triangle when the coarse grid finds no supported
   neighbourhood. Detours must connect to the exact goal pose and may be
   cancelled during search. In measured-floor mode, missing evidence can
   request a bounded camera view followed by reacquisition. SEE floor
   recovery reuses its 1,024 FK seeds.
   Information-placement preparation caches 12,000 poses cooperatively.
7. Transport Home, move, and reacquire. A fresh independent cylinder fit can
   reuse the earlier observed surface when the fitted centres and diameters
   agree and both surfaces pass the residual gate. Their combined coverage
   can reduce the position allowance. If the final pose hides the cylinder,
   allow a handoff only when the last observation's age plus motion-drift
   allowance fits the sampled solver neighbourhood. Otherwise observe again.
8. Recheck measured Home, stationary posture, the prepared solver frame and
   model hash, then let Sim replay the timed sequence in simulation time.
   Keepalive starts after Sim acknowledges the exact execution ID. Keepalive
   expiry, a route/scene change or a control failure stops execution.
   A five-second loaded-hold result must match the current execution and tick.
   If the result arrives before the 20 s path deadline, Pilot cancels the
   remaining commands and waits for Sim to confirm the stop before reporting
   success.

The uncertainty radius is a conservative engineering allowance. The 16 boundary
probes plus centre are a sampled check, not proof of an entire continuous disk.
The map uses observed floor cells, measured non-floor surfaces and a declared
starting stance; it cannot certify hidden obstacles, cables, dynamic surroundings
or hardware foot placement. A footprint contains the Go2 body/leg envelope and
filled arm-sphere projections, preserving gaps rather than using one enclosing
rectangle. Supported tracking uncertainty is 1 mm linear / 0.015 rad per rotary
channel; both certificates and live tracking checks use that same bound.
Selected floor and scan viewpoints reserve one additional tracking displacement
at their endpoints. This leaves room for the realized arrival to pass the next
ordinary collision certificate. The extra reserve uses the existing sphere
motion bounds for self and observed-surface separation; it changes viewpoint
admission, not path-certificate limits or the fixed Home target.
Coarse distance bounds are refined against the requested uncertainty threshold;
ordinary and reserved-endpoint queries use separate cache entries. An inconclusive
ordinary lower bound must not reject an otherwise valid reserved endpoint.
For floor-view candidates, the original global reserved endpoint test remains the
first pass. Original direct, simple, history and joint-search routes are tried
before considering extra candidates. If they fail, candidates with a clear
observed-surface gate but an inconclusive self gate may subdivide the same
double-tracking joint box. Every sub-box needs the original sphere-pair margin, and boxes extending
beyond joint limits, unresolved boxes, cancellation and budget exhaustion reject
the candidate. The second pass is bounded by 512 boxes per candidate and 12 s
overall; a fresh-base endpoint recheck has a separate 2 s limit. The original
30 s / 1,024-edge joint-search budget is shared by both candidate groups. The original
continuous arm-path and observed-surface certificates remain mandatory.
With at most six unknown cells in the requested footprint, floor-view scoring
counts cells whose four corners lie within the central 90% of the image (5%
border per side), and prioritizes their count before travel cost. The broader
search still ranks projected cell centres by coverage adjusted for travel cost. The continuous fallback covers the cell extents and rechecks the same
image border at the live base. This predicts visibility, not unoccluded depth;
only actual floor witnesses mark cells free. After the ordinary observation
budget, another request requires a measured decrease in unknown cells for the
same goal XY. Both parent and shared scan/grasp reservation enforce an absolute
cap of twice `search_limit`; no progress or the cap terminates with failure.
Collision margins, endpoint certificates, unknown-cell safety and path gates
are unchanged by this observation policy.
Pilot logs emit `MOBILE_FLOOR_SEARCH` with up to 4,096 unknown XY cells and
`MOBILE_FLOOR_CANDIDATE` for each examined candidate, including q, rank,
self-pair and observed-surface margins, subdivision outcome, and path outcome.
The truncation flag distinguishes a partial cell list. These logs are diagnostics,
not DDS commands, scene truth or physical collision certificates.
Floor-cell grouping keeps the same first measured depth pixel in each cell,
using stable numeric-key sorting so a large structured sort cannot monopolize
Python's GIL. After all direct floor-view routes fail, the planner tries an
existing certified return route and then bounded four-axis RRT-Connect: at most
64 goal roots, 512 tree nodes, 1,024 candidate edges and 30 seconds. Every edge
uses the existing continuous uncertainty-aware certificate. The complete proposal
is checked again against fresh measured joints and the current base before any
execution. Intermediate waypoints are retained for future certified returns.
Within that same search budget, certified clearance seeds are first connected
directly to the candidate goals. Mobile floor search supplies the current posture
with its linear joint retracted to one tracking allowance inside its lower bound,
followed by the recorded initial pose. A seed is usable only after its entire
incoming edge certifies, and its outgoing edge must also certify; neither the
retraction nor a seed-to-goal bridge bypasses collision checks.
Returns try a direct segment, retraction to the requested linear position, and
then retract/transform/extend before replaying the recorded history. The latter
holds both endpoint shapes at the same retracted linear position while changing
shape, then extends to the unchanged goal. All three complete edges need the
ordinary certificate; this can avoid replaying long roll reversals from history.
Floor search tries these simple return routes for the existing first 64 valid
goal roots before accepting the leading candidate's history replay. A long
history for the first-ranked viewpoint must not hide a short certified route to
a later viewpoint. The same phase, view and RRT budgets still apply.
Before executing a certified history return, the planner tries to skip redundant
bends using full continuous edge certificates. This uses only time remaining in
the first 30 seconds of return preparation, with at most 1,024 shortcut checks.
Budget exhaustion retains the certified remainder. The resulting path is checked
again from fresh measured joints/base; a lost shortcut requires rechecking the
original path before using it. The exact return goal and motion rates stay fixed.
When the cache supplies no admissible endpoint, continuous four-axis view IK may
refine a nearby pose for the remaining floor rectangle. Its alternative fallback
has a 30-second deadline and at most 1,024 unique geometry evaluations; it does not
add another RRT allowance. It uses the original collision/endpoint tracking
margins, inner joint bounds, and a 5% image reserve. A returned optimizer result
still needs exact endpoint admission, a direct continuous certificate from fresh
measured joints, and the original frustum/downward/range/novelty checks at the live
base. Unknown cells only become free after actual depth observations.
Continuous view IK also reserves the existing arm-base stability allowance
(2 mm and 0.25 degrees) against observed surfaces. For each sphere centre at
distance `r` from the arm base, this adds `2 mm + 2*r*sin(0.25 degrees/2)`;
rigid base motion does not change self-separation. The live base must still pass
that original stability guard and all original endpoint/path/view checks.
These are local planning limits; motion authority, phase/view budgets and physical
acceptance limits are unchanged.
During base motion, the checked Home target and base velocity share one motion
frame. The motion reader keeps only the latest sample, so a following arm-only
hold must not replace an unsampled velocity. Home tolerance is checked before
that frame is sent, and both ownership channels remain required. Timed execution
retains its exclusive-command contract: its stopped-base cancellation is one
cancel frame, without a following frame that could replace it.
Mobile mapping uses 10 mm cells with a fixed origin centred on the initial measured
base position. This separates narrow measured clearance from neighbouring obstacle
cells that a 40 mm raster can merge. Transport sampling uses half-cell spacing;
tracking margins and occupied-cell precedence stay unchanged. Rasterization forms
the exact union of the same inclusive margin rectangles using a difference array.
Swept-path membership uses a bounded summed-area map of unsafe cells: every
sampled footprint rectangle must contain zero unsafe cells. This is the same
half-cell translation / 0.05-radian sampling and inclusive rectangle test, without
rebuilding thousands of Python cell tuples at each pose on the DDS control tick.
The mask is rebuilt from current sets on each call; unknown and blocked cells
remain unsafe. Widely separated sparse maps retain the original bounded query.
The local map recentres a square window at the midpoint of the current base and
requested mapping destination. Its 200 by 200 cells fit the existing 40,000-cell
budget and retain the relevant transport corridor. Outside/evicted cells remain
unknown. This does not expand the declared free stance or discard collision-cloud
obstacles; a route outside measured coverage still requires actual observations.
Mobile D100 scanning may finish after at least two accepted views when the exact
observed cloud to be published meets the existing diameter and position-allowance
gates. It otherwise continues to the existing maximum of twelve views. This
optional task condition does not assert hidden-surface completeness; AdaPoinTr,
mesh validation, final observed-only fitting and independent hold checks remain.
C-band placement distinguishes measured obstacles from unknown floor. Occupied
goals are discarded. In measured-floor mode, unblocked unknown goals or missing
route coverage can trigger extra views. A known obstacle at the current transport
footprint is an explicit failure.
When the target is hidden and that unblocked floor request still has unknown
cells, another actual floor view can start without first returning to the target
viewpoint. Each view consumes the same floor budget. This neither marks the
target visible nor refreshes its timestamp. Once coverage clears, ordinary target
recovery and fresh planning resume before any base motion. Known blocked goals
cannot continue this loop, fresh planning discards the old request, and final
grasp reacquisition retains its existing target/robustness gates.
Base route planning additionally checks floor support around every sampled
footprint, including the starting stance. The padding is the existing base
position tolerance plus `2 R sin(yaw_tolerance / 2)`, where R is the transport
footprint's maximum radius. In measured-floor mode, missing starting clearance
requests an actual depth observation. In flat-floor mode, the padded starting
footprint must fit inside the map. Live base
checks still use the measured pose and original footprint. Arrival, freshness,
collision and physical hold limits remain unchanged.
Grasp placement separately reserves 4 mm for solver-XY drift during execution.
The body must stay within 3 mm translation and 0.5 degree rotation, and its actual
full-transform projection must remain inside that reserved 4 mm. These measured
engineering allowances are not statistical guarantees. A narrower supported
region can therefore be rejected before any motion. Target-fit conditioning
saturates at a half-circle of coverage; observing the far side cannot make an
otherwise identical cylinder fit less certain. Identified target points remain
in the collision map even inside the broad robot-body removal box.

`payload/config/pilot/mobile_manipulation.yaml` controls budgets and conservative
error allowances. All input q values are canonical linear metres, roll radians
and per-node bends; displayed q3/q4 are total segment bends. Solver offset and
node count are recorded in the model manifest.

The integrated Poisson mesher requests a 4 mm grid and explicitly allows up to
8 mm when the existing grid/triangle budget is reached. Only budget exceptions
trigger a retry. The published diagnostics retain requested/effective spacing
and all attempts; geometry quality failures are still failures. This inferred
surface is separate from the observed points used for cylinder localization.

## Verification

`workbench/research/experiments/mobile_manipulation/installed_ui.py` exercises the
published UI backend through its installed configuration, using the normal
remote Pilot and Sim services. Run it in the registered UI service's published
image with only the driver and evidence directory mounted. The ordinary UI must
be stopped first because the driver uses that exact UI endpoint and security
identity. No sibling runtime source is mounted for installed acceptance. It
checks both decoded WebRTC streams, target role, measured torque/claws/Home and
the new object revision before submitting the mobile intents. Fixture placement
goes only to Sim. Completion requires the parent's independent loaded-hold
result, rather than an operator acknowledgement. `--video` records both streams.
`--preflight-only` is explicitly labelled as a Home check; development diagnoses
with a patched service use `--evaluation-mode development` and are not installed
acceptance evidence.

Host checks cover state transitions, unknown-space rejection, base settling,
source/capture-time association, bounded correction loops, real analytic
interior-goal selection, operator intents, Sim-time replay/heartbeat, Robot
rejection and continuous loaded hold criteria. These are software evidence.
Waiting for inference holds one checked joint setpoint; measured drift never
silently becomes a new transport posture. Contact evaluation must reach the
final executed physics tick before a successful task can be reported. Stale
success at an earlier tick cannot authorize early completion.

RGB-D acquisition retries only `SimCameraTimeout` (no sample within the receive
window). Transport, decoder and camera lifecycle errors retain their original
reason and fail the workflow. An empty receive window does not establish that
the publisher stopped; compare a fresh source-fenced subscriber with the
workflow's waiting subscriber before changing their lifetime or freshness rules.

Floor observation and lost-target recovery each have a bounded attempt counter
under the existing total deadline. Looking down must not spend the opportunity
to recover the target afterward. Floor planning skips already attempted camera
views and reports missing/blocked footprint cells; predicted visibility never
marks those cells free. Only an actual accepted RGB-D observation updates them.
Before thinning the collision cloud, mapping retains one measured depth point
per observed floor cell. These points pass the same arm/body exclusion and
occupied cells still override free space. Floor looks reuse the existing
12,000-pose FK cache, prioritize missing cells in the proposed goal footprint,
and project them with the received camera calibration. If the goal footprint
is already observed, the search can cover the surrounding approach instead.
Every selected arm segment still requires the ordinary collision certificate.

The isolated physics probe is maintained in:

```
python -m workbench.research.experiments.mobile_manipulation \
  --output workbench/evidence/generated/mobile-physics-RUN
```

It constructs the actual runtime Genesis scene and checks Sim-time playback;
it does not claim a full RGB-D/DDS/mobile acceptance test. `--locomotion raibert`
is an explicit alternative-backend probe when the configured PyMPC environment
is unavailable; its results must not be presented as PyMPC validation.

Live acceptance still requires installed Pilot+Sim with ROS, model assets and the
configured locomotion dependencies: acquire from varied initial placements,
scan from a selected stance, walk into the C-band, then wrap/lift/hold using
interpolated paths. The planner must not receive fixture object pose/mesh/diameter
truth beyond the declared D100 task prior. Test target loss, invisible final
handoff, delayed telemetry, cancellation, model/scene/lease replacement and
unsupported terrain. Record partial outcomes rather than substituting fake
telemetry or considering a completed command path a successful grasp.

Measured runtime probes on 2026-11-15: native research Python cannot initialize
the configured PyMPC backend because Pinocchio is absent. With explicit Raibert,
a measured Home return followed by a 0.2 s replay passed. The encoder metadata,
render-replica joint state and body root agreed in that physics snapshot. The
ungrasped cylinder correctly failed the physical hold evaluation. Starting a
hold at the unsettled ordinary spawn failed tracking; application spawn and
nominal Home are different poses.

The initial learned 20 s anchor path failed tracking at 5 s in the explicit
Raibert probe. The repair replaces runtime pose writes with position actuators:
arm KP/KV 200/20, linear KP/KV 2000/200, force limit 100. The old kinematic mode
remains explicit and cannot run timed hugs. Prebuilt `*.physics.urdf` models
open the actuator limits and include camera collision; `*.physics-open.urdf`
also fix the claws open for a diagnostic comparison with the teacher. The
original planning URDFs retain their original bytes. Both camera replicas and
physics use measured joints. The default integration uses four substeps per
10 ms tick. Arm, floor and feet friction are 0.5, 0.01 and 0.8 respectively;
locomotion setup changes foot friction without overriding the arm material.

Research and runtime share contact-face math, assembly-contact exclusions and
loaded-hold math. Every node keeps its own local protected-face axis. Wrong-face
contact interrupts the hold window; camera/body collision, excessive penetration
or a joint-bound/spread failure remains an episode fault. Sim publishes a hashed
physics profile; Pilot rejects missing/mismatched dynamics or Robot mirroring.
This profile is a compatibility check, not proof of a successful grasp.
It also fences the effective command slew. The Sim bend-rate default is
0.3 rad/s per node, matching the validated paths. The old hardware-derived
0.28777 rad/s fallback accumulated up to 14 degrees of segment-angle lag when
silently applied after phase alignment; a lower-rate configuration now rejects
an incompatible timed path. No rate limiter bypass is added.

The installed normal Sim image provides Pinocchio and PyMPC even though the
native research venv does not. The maintained benchmark can use that image with
read-only source inputs, without starting normal services or building an image:

```
python -m workbench.tools.bench run mobile-hug \
  --install /absolute/current/install --instance SYSTEM --gpu GPU-UUID \
  --input config=/absolute/checkout/payload/config/sim/config.yaml \
  --input data=/absolute/checkout/payload/data \
  --input sim_source=/absolute/checkout/payload/runtime/docker/sim/app \
  --input protocol_source=/absolute/checkout/payload/runtime/common/protocol \
  --param 'base="free"' --param fixed_open_claws=false \
  --output workbench/evidence/generated/mobile-free-RUN
```

Add `--param video=true` for a pure MP4 per anchor, or `--param 'anchors=[0]'`
for one anchor. Genesis recording writes directly to that run's output at
simulation-time cadence. A fixed-base/fixed-open test
is diagnostic only. The first repaired fixed-base anchor passed a five-second
hold. A subsequent free-body PyMPC batch replayed all three paths, but its final
continuous hold windows were only 2.28, 0.73 and 2.88 s: all three failed
acceptance. Those fixtures still used stale world XY after the body settled;
the current probe places the cylinder at solver XY relative to the measured
settled body. The final corrected five-case matrix passed: three active-claw
anchors, fixed-open anchor 0 and the actual planner's selected interior point.
All reached a full five-second hold at 10.11–10.18 simulation seconds. Recorded
body histories satisfied the reserved drift bounds too. Videos are in
`workbench/evidence/generated/mobile-repair-20261115/final-v8/work/probe/run`.
Normal Sim/Pilot services remained stopped. Full-cycle success is not established.

Generate an analytic interior fixture in the prepared developer environment with
`python -m workbench.research.experiments.mobile_manipulation.planning --output FIXTURE.json`.
Run `mobile-hug-case` with the same four source/data inputs as above plus
`--input fixture=/absolute/FIXTURE.json`. `--param compare_claws=true` selects the
five-case comparison. The planning probe's declared floor and target are fixture
truth; its output must never replace measured RGB-D in the live workflow.

The probe returns zero for a completed short replay; with `--anchor 0|1|2`, it
also requires independent physical hold success. A JSON `replay_completed`
value alone never establishes grasp success. Reports go to the explicitly
selected generated-evidence directory. Do not send fixture coordinates back
into Pilot planning.
