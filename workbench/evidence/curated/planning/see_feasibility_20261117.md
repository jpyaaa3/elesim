# SEE integration feasibility — 2026-11-17

Historical feasibility assessment (2026-11-17). Subsequent implementation and
offline checks are recorded in [the integration checkpoint](see_integration_20261118.json).
The proposal below is not a claim that every integration step is complete.

## Inspected upstream

Official repository: https://github.com/robotic-esp/see-public
Research group confirmation: https://robotic-esp.com/code/see/
MIT license; preserve upstream notices and pin a commit before implementation.
The inspected master files include:

- `see_core/src/see_core.cpp` (Git blob `ab064be12c2424b5d6876e00ee4a3a8bfef57f07`)
- `see_core/include/see_core/see_core.h`
- `see_core/nodes/see_main.cpp`
- `see_core/CMakeLists.txt`
- `see_common/include/see_common/{abstract_core,common_structs,pcl_types}.h`

Core API: `UpdatePointCloud(cloud, view)`, `GetNBV()`, `GetViewCloud()`,
`UpdateNBV(view)`, `IsDone()`. Each observation must be expressed in a common
frame together with its measured sensor position/direction. Feed individual
accepted observations, not the entire accumulated map again on every update.
`SeeView` stores position and viewing direction, not full camera orientation.
EleSim must resolve optical roll and validate its rectangular image frustum.

The ROS 1 node handles subscriptions, TF/parameters, publication and constraint
handshakes. The core is mostly C++, but still includes ROS logging/header
references; it is not an already ROS-free Python library. Build dependencies
include PCL, Eigen, Boost, NLOPT, Lemon and OpenMP usage. Official build uses
catkin/ROS Noetic; installing it unchanged is not ROS 2 integration.

`SelectNBVFromGraph` uses frontier graph connectivity and camera Euclidean
translation distance. It does not price EleSim joint motion or collision detours.
`UpdateNBV` supports externally constrained proposals, but an unchanged returned
position can remove the current frontier. It is not a generic accept/ack API.
`GetViewCloud` exposes proposals; expose valid frontier IDs explicitly rather
than treating every historical array entry as an active proposal.
`IsDone` can mean no remaining frontiers (including rejected ones), and can also
be set on invalid parameters/empty initial data. It is not proof of a complete
object, an observed floor or a feasible grasp.

## EleSim integration proposal

Preserve upstream core mathematics; extract a small C++ library with ROS logging
removed/replaced and explicit CMake dependencies. Bind it to Pilot Python
(e.g. pybind11). Keep it within the Pilot deployment; no fifth DDS application,
ROS 1 bridge, Robot dependency or direct actuator access. Run expensive planning
away from DDS/control callbacks with bounded input, cancellation/deadline handling
and bounded thread use. Whether a worker process is needed requires profiling.
Package native dependencies and library in the normal Pilot release, not host APT.

1. Add a Pilot-owned SEE adapter accepting measured pointcloud frames, calibrated
   camera poses/intrinsics and a bounded task ROI. Separate observed points from
   AdaPoinTr-completed geometry; inferred surfaces must not count as measurements.
2. In `reconstruction/scan.py` / `reconstruction/live_scan.py`, use accepted,
   registered observations in the stable scan frame; retain identity/sequence,
   overlap and stationary-capture checks. Transform proposals back through the
   measured body/arm/camera frames before evaluating joint configurations.
3. Replace proposal generation/scoring at `vision/multiview.py:ViewPlanner.choose`.
   With a fixed base, four arm DOFs cannot generally realize an arbitrary position
   plus optical direction (five constraints). Solve for useful frontier visibility
   within range/FOV rather than forcing exact SEE pose matching. Re-evaluate gain
   and occlusion at the achieved pose. Reuse cached reachable FK as IK seeds if
   helpful; Halton itself need not be banned.
4. Rank feasible proposals with certified joint paths, travel/settling time and
   next-stage return cost. Preserve existing collision and authority checks.
5. `mobile_manipulation/runtime.py:_map_search_prepare` is a separate required
   integration: SEE object coverage does not replace floor free-space evidence.
   Preserve the observed-free grid and required swept/footprint cells. Jointly
   evaluate task-relevant floor visibility and object visibility, with bounded
   separate floor looks when simultaneous visibility is impossible. Do not feed
   all floor points into an unbounded surface-coverage objective.
6. Keep initial target acquisition: SEE needs an initial observation and does not
   solve blind semantic object search. Stop for task sufficiency, not mandatory
   full-scene density coverage. Planner exhaustion must remain distinct from
   successful completion.

## Bounded evaluation before default replacement

- First build only the core/adapter in the supported development/release build
  environment; verify isolated Pilot packaging. No host dependency installation.
- Replay recorded real scan observations to test frame/density handling, frontier
  proposals, non-finite/empty inputs, rejected views, reset and cancellation.
  Replay assesses computation and reachable proposals; it cannot establish actual
  coverage of unseen surfaces at newly proposed views.
- Compare achieved FK visibility and certified travel/return duration against the
  existing planner on the same observed state. Explicitly test low-DOF unreachable
  proposals, asymmetric camera FOV and object/floor simultaneous visibility.
- Only then run a bounded closed-loop Sim comparison with identical fixture,
  camera noise, acceptance thresholds and budgets. Measure useful observations,
  joint travel, total scan+return time, achieved coverage and task readiness.
  Fewer views alone is not success if reconstruction or floor safety worsens.
- Do not repeat full run49 just to test library compatibility. Do not raise its
  phase deadline to hide an expensive viewpoint choice.

Conclusion: recommend a Pilot-local adaptation of the official core plus
robot-specific feasible-view selection. ROS 1 transport is avoidable. The main
unknown is useful reachable proposals for this arm, not availability of a pointcloud
input. No speedup, view count or closed-loop success has been established yet.
