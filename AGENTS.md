# EleSim Maintenance Guide

## Start here

- For workstation transfer, test reduction and Sim control, start with [HANDOFF.md](HANDOFF.md).
- For EleSim UI work on a new PC, read [the UI handoff](docs/elesim-ui-handoff.md)
  for mock launch commands, operator controls, window icons and update scopes.
- On a replacement workstation, read [the boot and installer handoff](docs/boot-handoff.md)
  before reusing an installation or reconnecting to existing systems.
- `docs/status.md` alone owns current progress, unresolved limitations and
  acceptance gates. Historical passing tests do not prove the current revision.
- When taking over robot-arm work on a new machine, start with
  `docs/arm-codex-handoff.md` for model history, policy recovery and Sim replay.
- Before resuming mobile experiments, read
  `workbench/evidence/curated/planning/mobile_resume_20261117.md`.
  Resume from its recorded deployment and failure; do not repeat completed setup
  or a long experiment unchanged. Keep the checkpoint updated when work stops.
- Preserve unrelated local edits, experiment evidence and diagnostic output.
  Check Git state rather than trusting old handoffs about uncommitted changes.
- Keep acceptance criteria explicit; do not silently relax or expand them.
- Read the relevant documents before changing their boundaries:

  | Change | Required reference |
  | --- | --- |
  | Process, model, configuration, protocol or media | `docs/architecture.md` |
  | Installer and connection manager | `docs/setup.md` |
  | Release or multi-host deployment | `docs/deployment.md` |
  | Wire schema, authority or QoS | `docs/dds_contracts.md` |
  | Configuration fields | `docs/configuration.md` |
  | Offline experiments | `docs/research.md`, `workbench/AGENTS.md` |

## Architecture and ownership

- Four deployable applications: Pilot owns perception/planning/target generation;
  UI owns operator presentation/intent; Sim owns Genesis/virtual I/O/rendering;
  Robot owns physical I/O, limits, deadman and local safety.
- Container sources: `payload/runtime/docker/{pilot,sim,ui}`. Native Robot:
  `payload/runtime/native/robot`. Each `app/` is a Python project root.
  Setup/dev sources live in `payload/runtime/docker/{setup,dev}`.
- Deployments must not import sibling implementations. UI must not run Pilot
  workflows; Robot must not depend on IK, Genesis, model builders or UI.
  Do not introduce compatibility launchers/re-exports to hide isolation failures.
- Direct ROS 2/DDS carries control and coherent latest-only RGBD. Observer and
  hand-eye pixels use WebRTC DTLS/SRTP. There is no Router or ZMQ; do not restart
  that completed refactor. TURN carries media only, never DDS.
- Shared wire definitions live in `payload/runtime/common/elesim_interfaces`;
  validation/transport primitives live in `payload/runtime/common/protocol`.
  Protocol changes require a schema/version decision, registry updates and tests.
  Generated typed services/actions are not automatically runtime-wired.
- Robot/Sim own motion leases; Sim separately owns UI simulation sessions.
  Discovery grants neither. Preserve boot IDs, epochs, tokens, sequences and
  local deadman/lease expiry behavior.
- Preserve exact source endpoint + boot admission. The startup queue holds at
  most 512 envelopes for one heartbeat timeout; Pilot retries target selection
  at the discovery interval. Do not weaken validation, make control transient-local,
  or replace bounded queues with unbounded ones.
- `elesim-unitree-bridge` alone owns private Unitree DDS. Robot uses bounded,
  credential-checked Unix IPC. It is not another inter-host application. Bridge
  failure must not skip arm safe-hold, torque-off or hardware cleanup.
- `model/` owns model generation. Runtime model bundles are immutable inputs;
  Sim rebuilds only with explicit `ELESIM_SIM_DEV_REBUILD=1`.
- Source defaults live in deployment `config/`; installed config belongs under
  the installation prefix. Nested Python `config/` packages are code: never
  filter build contents recursively by basename.

## Installation, security and operations

- Use installation-scoped Compose/resources and exact ownership manifests;
  preserve manifest-owned legacy installs. Never auto-adopt unknown resources,
  rebind a mismatched Docker Engine, prune globally or delete broad directories.
- Installation generates artifacts; update publishes an immutable release.
  `elesim-update` preserves instance pins and does not restart services or mutate
  an attached source checkout. Explicit registration/replacement and scoped
  `elesim-instance <system> up` activate the release.
- Build all selected hosts before launching roles. Security rotation is an
  all-host transaction with rollback; resume only previously running roles.
- Setup GUI is loopback/token protected and has no Docker socket or deletion
  channel. Use host ownership-validated uninstall; preserve its manifest/wrapper
  until cleanup completes. Never own external source, credentials or keystores.
- Keep DDS address/interface separate from SSH management host/port. Static peers
  only seed discovery; neither SSH forwarding nor TURN makes DDS cross NAT.
  Do not infer DDS/media readiness from SSH or container-running status.
- Bind DDS to the configured interface and match system/domain/RMW/discovery/
  security across participants. Domain IDs are not security boundaries.
- `trusted-network` is plaintext for controlled LAN/routed VPN only; shared or
  untrusted networks require role-scoped SROS2 Enforce. Keep the Authority/CA
  private keys on the operator host; distribute only assigned enclaves.
- Never commit secrets, keystores or copied private host configuration. TURN
  static secrets belong only to Sim/Coturn; UI gets session credentials.
- Unitree plaintext stays on the private Jetson-GO2 NIC/domain, never the shared
  network. Do not widen EleSim SROS2 permissions for Unitree topics.
- Preserve host Python/CUDA/ROS/APT state in container installs. Do not change host
  MTU, routes, firewall, SSH or Tailscale to work around an application failure
  without explicit authorization. Leave unrelated services/jobs alone.
- Specific GPU mode uses one Compose `device_ids` reservation; do not reapply the
  host GPU index through in-container `CUDA_VISIBLE_DEVICES`. CPU mode disables
  GPU access and the Genesis GPU backend. Remote Sim is headless with both camera
  streams; a native Viewer needs explicit display attachment.
- Coturn shell commands retain escaped `$$` variables and a one-element script
  list. Log archives reject symlinks; archive failure must still attempt shutdown
  and return failure. Temporary Viewer X access must be revoked afterward.
- Label multi-host commands with their owning machine. Scoped log Ctrl+C stops
  following, not detached services. Use scoped lifecycle operations.

## Verification

- Test the owning package. Cross-process changes also need the real-RMW
  `workbench/tests/system/smoke_topology.py`. Installer copy/filter changes must
  check generated contexts and isolated wheels, including nested Python packages.
- Use the known installation's generated `<prefix>/bin/elesim-dev` when usable.
  This is one persistent install-scoped development attachment, not a source-tree
  command or a separate Compose project. Do not search other installs for old
  containers or create ad hoc images/containers to substitute for it.
- If the wrapper or pinned daemon is unavailable, run relevant host-only tests
  and report partial evidence and each omitted gate with its reason. Do not
  install missing scientific/ROS dependencies into host Python or retry endlessly.
- Canonical commands, from the installation's `bin/`:

  ```bash
  ./elesim-dev python3 workbench/tools/quality/check.py --group required
  # Also for structural, installer, protocol or release changes:
  ./elesim-dev python3 workbench/tools/quality/check.py --group extended
  ./elesim-dev python3 workbench/tools/release/build.py
  ./elesim-dev python3 workbench/tools/release/verify.py dist/releases
  ```

- Release trees contain four applications plus `infra`; infra is not a fifth
  application. Source imports alone do not prove isolated installation works.
- Record actual networking, SROS2 enforcement, GPU rendering, TURN/NAT, media,
  camera and hardware tests separately. Unit tests cannot establish these gates.

## Code, documentation and Git

- Keep ownership clear; split unrelated responsibilities, not cohesive code merely
  to reduce line count. Prefer domain objects/structured parsers over ad hoc
  dictionaries or string rewriting. Comments explain constraints and decisions.
- `README.md` is the Korean operator guide. Keep it consistent with generated
  commands. Put implementation detail in the owning docs and execution history in
  status/checkpoints, not this file. Do not accumulate test counts or stale commit
  inventories here.
- `workbench/tests/` owns validation, `workbench/research/` offline experiments,
  `workbench/tools/` developer helpers, `model/` builders, `installer/` bootstrap.
- A read-only `.git` sandbox mount does not imply filesystem corruption. Check
  parent filesystem/kernel evidence before diagnosing a WSL/ext4 failure.
- When commit/push is authorized and sandbox permissions block it, perform the
  direct Git operation with elevated permission. Do not use temporary clones or
  alternate repositories; preserve configured remotes and history.
