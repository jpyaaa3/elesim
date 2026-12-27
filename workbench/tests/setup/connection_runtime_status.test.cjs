// Run with: node --test workbench/tests/setup/connection_runtime_status.test.cjs
const {test} = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const source = fs.readFileSync(path.resolve(__dirname,
  '../../../payload/runtime/docker/setup/app/elesim_connections/connection_manager_web/app.js'), 'utf8');

function loadFunction(context, name) {
  const match = source.match(new RegExp(`(?:async )?function ${name}\\([^]*?\\n}`));
  assert.ok(match, `Cannot extract ${name} from app.js`);
  vm.runInContext(match[0], context);
}

test('busy jobs hide old state and reject a late pre-start status response', async () => {
  const controls = {'job-status': {dataset: {status: 'idle'}},
    'runtime-status': {textContent: 'com1: unregistered; com2: stopped'}};
  const replies = [];
  const context = vm.createContext({
    runtimeRevision: 0, runtimeReady: true, runtimePollInFlight: false,
    workflowApplied: true, byId: id => controls[id], t: key => key,
    api: () => new Promise(resolve => replies.push(resolve)), updateWorkflow() {},
    renderRuntimeStatus: value => {controls['runtime-status'].textContent = value.state;},
  });
  for (const name of ['renderRuntimeJobStatus', 'pollRuntimeStatus']) {
    loadFunction(context, name);
  }
  const stale = context.pollRuntimeStatus();
  controls['job-status'].dataset.status = 'running';
  context.renderRuntimeJobStatus({status: 'running', action: 'start'});
  assert.match(controls['runtime-status'].textContent, /action.start.*runtime.updating/);
  assert.equal(context.runtimeReady, false);
  replies.shift()({state: 'unregistered'});
  await stale;
  assert.match(controls['runtime-status'].textContent, /runtime.updating/);
  await context.pollRuntimeStatus();
  assert.equal(replies.length, 0);
  controls['job-status'].dataset.status = 'cancelling';
  context.renderRuntimeJobStatus({status: 'cancelling', action: 'start'});
  assert.match(controls['runtime-status'].textContent, /job.cancelling/);
  controls['job-status'].dataset.status = 'completed';
  const fresh = context.pollRuntimeStatus();
  replies.shift()({state: 'running'});
  await fresh;
  assert.equal(controls['runtime-status'].textContent, 'running');
});

for (const status of ['completed', 'failed', 'cancelled']) {
  test(`${status} job refreshes status after the busy placeholder`, async () => {
    const controls = Object.fromEntries(['job-status', 'job-log', 'runtime-status', 'save'].map(
      id => [id, {dataset: {status: 'running'}, textContent: '', focus() {}}]));
    let refreshes = 0;
    const context = vm.createContext({
      byId: id => controls[id], t: key => key,
      api: async () => ({status, action: 'start', logs: []}),
      runtimeRevision: 1, workflowStarted: false, pollTimer: null, jobPollInFlight: false,
      restoreRuntimeOptions() {}, workflowStepForAction: () => 'start',
      setWorkflowStepState() {}, markWorkflowDirty() {}, setJobRunning() {}, updateWorkflow() {},
      pollRuntimeStatus() {refreshes++;}, showError(error) {throw error;},
    });
    loadFunction(context, 'pollJob');
    await context.pollJob();
    assert.equal(controls['runtime-status'].textContent, 'runtime.refreshing');
    assert.equal(refreshes, 1);
    assert.equal(context.workflowStarted, status === 'completed');
  });
}

test('runtime stop completion refreshes status and enables another start', async () => {
  const controls = Object.fromEntries(['job-status', 'job-log', 'runtime-status', 'save'].map(
    id => [id, {dataset: {status: 'running'}, textContent: '', focus() {}}]));
  let refreshes = 0;
  const context = vm.createContext({
    byId: id => controls[id], t: key => key,
    api: async () => ({status: 'completed', action: 'stop', logs: []}),
    runtimeRevision: 1, workflowStarted: true, pollTimer: null, jobPollInFlight: false,
    restoreRuntimeOptions() {}, workflowStepForAction: () => '',
    setWorkflowStepState() {}, markWorkflowDirty() {}, setJobRunning() {}, updateWorkflow() {},
    pollRuntimeStatus() {refreshes++;}, showError(error) {throw error;},
  });
  loadFunction(context, 'pollJob');
  await context.pollJob();
  assert.equal(context.workflowStarted, false);
  assert.equal(refreshes, 1);
});

test('slow job status requests do not overlap', async () => {
  const controls = Object.fromEntries(['job-status', 'job-log', 'runtime-status'].map(
    id => [id, {dataset: {status: 'running'}, textContent: ''}]));
  const replies = [];
  const context = vm.createContext({
    byId: id => controls[id], t: key => key,
    api: () => new Promise(resolve => replies.push(resolve)),
    runtimeRevision: 1, workflowStarted: false, pollTimer: null, jobPollInFlight: false,
    restoreRuntimeOptions() {}, workflowStepForAction: () => '',
    setWorkflowStepState() {}, setJobRunning() {}, updateWorkflow() {},
    pollRuntimeStatus() {}, showError(error) {throw error;},
  });
  loadFunction(context, 'pollJob');
  const slow = context.pollJob();
  const overlap = context.pollJob();
  assert.equal(replies.length, 1);
  replies.shift()({status: 'completed', action: 'start', logs: []});
  await Promise.all([slow, overlap]);
  assert.equal(controls['job-status'].dataset.status, 'completed');
  assert.equal(context.jobPollInFlight, false);
});

test('a completed host is shown while another host is still pending', async () => {
  const pending = new Map(), renders = [];
  const context = vm.createContext({
    runtimeRevision: 0, runtimeReady: false, runtimePollInFlight: false,
    workflowApplied: true, byId: () => ({dataset: {status: 'completed'}}),
    api: url => url === '/api/runtime/hosts'
      ? Promise.resolve({hosts: [{host_id: 'fast', state: 'checking'}, {host_id: 'slow', state: 'checking'}]})
      : new Promise(resolve => pending.set(url, resolve)),
    renderRuntimeStatus: value => renders.push(JSON.parse(JSON.stringify(value))),
    updateWorkflow() {}, encodeURIComponent,
  });
  loadFunction(context, 'pollRuntimeStatus');
  const polling = context.pollRuntimeStatus();
  await new Promise(resolve => setImmediate(resolve));
  assert.equal(pending.size, 2);
  pending.get('/api/runtime?host=fast')({hosts: [{host_id: 'fast', state: 'running'}]});
  await new Promise(resolve => setImmediate(resolve));
  assert.deepEqual(renders.at(-1).hosts.map(host => host.state), ['running', 'checking']);
  pending.get('/api/runtime?host=slow')({hosts: [{host_id: 'slow', state: 'stopped'}]});
  await polling;
  assert.deepEqual(renders.at(-1).hosts.map(host => host.state), ['running', 'stopped']);
});

test('UI GPU selection survives status refreshes independently of Pilot compute', () => {
  const controls = Object.fromEntries(['pilot', 'sim', 'ui'].flatMap(role => [
    [`${role}-gpu-inherit`, {checked: false}], [`${role}-gpu-device`, {value: ''}],
  ]));
  const context = vm.createContext({
    gpuPolicies: {pilot: {mode: 'unknown'}, sim: {mode: 'unknown'}, ui: {mode: 'unknown'}},
    gpuDevices: {}, byId: id => controls[id], updateRuntimeOptions() {}, updateGpuDeviceOptions() {},
  });
  loadFunction(context, 'applyRuntimeGpuPolicies');
  const host = {roles: ['pilot', 'ui'], gpu_policy: {
    pilot: {mode: 'cpu'}, ui: {mode: 'inherit', selected_mode: 'specific', selected_device: '0'},
  }, gpu_devices: [{index: '0', uuid: 'GPU-display'}]};
  context.applyRuntimeGpuPolicies([host]);
  assert.equal(controls['ui-gpu-inherit'].checked, true);
  assert.equal(controls['ui-gpu-device'].value, '0');
  assert.equal(controls['pilot-gpu-inherit'].checked, false);
  controls['ui-gpu-inherit'].checked = false;
  context.applyRuntimeGpuPolicies([host]);
  assert.equal(controls['ui-gpu-inherit'].checked, false);
});

test('pending host polls preserve draft GPU choices and device inventory', () => {
  const controls = Object.fromEntries(['pilot', 'sim', 'ui'].flatMap(role => [
    [`${role}-gpu-inherit`, {checked: false}], [`${role}-gpu-device`, {value: ''}],
  ]));
  const context = vm.createContext({
    gpuPolicies: {pilot: {mode: 'unknown'}, sim: {mode: 'unknown'}, ui: {mode: 'unknown'}},
    gpuDevices: {}, byId: id => controls[id], updateRuntimeOptions() {}, updateGpuDeviceOptions() {},
  });
  loadFunction(context, 'applyRuntimeGpuPolicies');
  const host = {roles: ['pilot', 'ui'], gpu_policy: {
    pilot: {mode: 'inherit'}, ui: {mode: 'inherit', selected_mode: 'cpu'},
  }, gpu_devices: [{index: '0', uuid: 'GPU-compute'}, {index: '1', uuid: 'GPU-display'}]};
  context.applyRuntimeGpuPolicies([host]);
  controls['pilot-gpu-inherit'].checked = false;
  controls['ui-gpu-inherit'].checked = true;
  controls['ui-gpu-device'].value = '1';
  context.applyRuntimeGpuPolicies([{roles: host.roles, state: 'checking'}]);
  assert.equal(context.gpuPolicies.pilot.mode, 'inherit');
  assert.equal(context.gpuDevices.ui.length, 2);
  context.applyRuntimeGpuPolicies([host]);
  assert.equal(controls['pilot-gpu-inherit'].checked, false);
  assert.equal(controls['ui-gpu-inherit'].checked, true);
  assert.equal(controls['ui-gpu-device'].value, '1');
  context.applyRuntimeGpuPolicies([{roles: host.roles, state: 'unreachable'}]);
  assert.equal(context.gpuPolicies.pilot.mode, 'unknown');
  assert.equal(context.gpuDevices.ui.length, 0);
});

function bootControlsHarness() {
  const controls = Object.fromEntries(['pilot', 'sim', 'ui'].flatMap(role => [
    [`${role}-gpu-inherit`, {checked: false, disabled: true}],
    [`${role}-gpu-device`, {
      value: '', disabled: true, options: [],
      replaceChildren(...options) {this.options = options; this.value = options[0]?.value || '';},
    }],
  ]));
  for (const id of ['headless', 'apply', 'runtime-start', 'save', 'job-status', 'runtime-status']) {
    controls[id] = {checked: id === 'headless', disabled: true, dataset: {status: 'completed'}};
  }
  const context = vm.createContext({
    renderChangeScope() {},
    workflowSaved: true, workflowApplied: true, workflowStarted: false, pageReady: true,
    jobSubmissionPending: false, runtimeOptionsLocked: false, runtimeReady: false,
    runtimeRevision: 0, runtimePollInFlight: false, gpuInheritAvailable: true,
    gpuPolicies: {pilot: {mode: 'unknown'}, sim: {mode: 'unknown'}, ui: {mode: 'unknown'}},
    gpuDevices: {pilot: [], sim: [], ui: []},
    byId: id => controls[id], t: key => key, encodeURIComponent,
    document: {
      querySelector: () => ({classList: {toggle() {}}, setAttribute() {}}),
      createElement: () => ({value: '', textContent: '', title: ''}),
    },
    setWorkflowStepEnabled(step, enabled) {
      controls[step === 'apply' ? 'apply' : 'save'].disabled = !enabled;
    },
    setWorkflowButtonsEnabled(_, states) {
      for (const [id, enabled] of Object.entries(states)) controls[id].disabled = !enabled;
    },
  });
  for (const name of ['updateGpuDeviceOptions', 'updateRuntimeOptions', 'applyRuntimeGpuPolicies',
    'updateWorkflow', 'renderRuntimeStatus', 'pollRuntimeStatus', 'markWorkflowDirty',
    'restoreRuntimeOptions', 'setRuntimeOptionsLocked']) {
    loadFunction(context, name);
  }
  context.setWorkflowStepState = () => {};
  return {context, controls};
}

function readyBootHosts() {
  return [
    {host_id: 'laptop', roles: ['pilot', 'ui'], state: 'stopped', reachable: true,
      inventory_ready: true, gpu_policy: {
        pilot: {mode: 'cpu'}, ui: {mode: 'inherit', selected_mode: 'cpu', selected_device: ''},
      }, gpu_devices: [{index: '0', uuid: 'GPU-display'}, {index: '1', uuid: 'GPU-other'}]},
    {host_id: 'server', roles: ['sim'], state: 'stopped', reachable: true,
      inventory_ready: true, gpu_policy: {sim: {mode: 'inherit'}},
      gpu_devices: [{index: '2', uuid: 'GPU-sim'}]},
  ];
}

test('Pilot and Sim restore scoped GPU selections without overwriting operator edits', () => {
  const {context, controls} = bootControlsHarness();
  loadFunction(context, 'runtimeLaunchOptions');
  const hosts = readyBootHosts();
  context.gpuPolicies.pilot = {mode: 'inherit'};
  controls['pilot-gpu-inherit'].checked = true;
  hosts[0].gpu_policy.pilot = {mode: 'inherit', selected_mode: 'cpu', selection_scope: 'alpha'};
  hosts[1].gpu_policy.sim = {mode: 'inherit', selected_mode: 'specific', selected_device: '2', selection_scope: 'alpha'};
  context.applyRuntimeGpuPolicies(hosts);
  assert.equal(context.runtimeLaunchOptions().pilot_gpu_inherit, false);
  assert.equal(context.runtimeLaunchOptions().sim_gpu_device, '2');
  controls['pilot-gpu-inherit'].checked = true;
  controls['pilot-gpu-device'].value = '0';
  controls['sim-gpu-inherit'].checked = false;
  context.applyRuntimeGpuPolicies(hosts);
  assert.equal(context.runtimeLaunchOptions().pilot_gpu_device, '0');
  assert.equal(context.runtimeLaunchOptions().sim_gpu_inherit, false);
  assert.equal(context.runtimeLaunchOptions().sim_gpu_device, '');
  hosts[1].gpu_policy.sim.selection_scope = 'beta';
  hosts[1].gpu_policy.sim.selected_device = 'GPU-new';
  context.applyRuntimeGpuPolicies(hosts);
  assert.equal(context.runtimeLaunchOptions().sim_gpu_device, 'GPU-new');
  assert.equal(context.runtimeLaunchOptions().pilot_gpu_device, '0');
});

test('Genesis Headless defaults on and round-trips the inverse viewer flag after failed starts', () => {
  const {context, controls} = bootControlsHarness();
  loadFunction(context, 'runtimeLaunchOptions');
  assert.equal(context.runtimeLaunchOptions().viewer, false);
  for (const viewer of [true, false]) {
    context.restoreRuntimeOptions({action: 'start', status: 'failed', runtime_options: {viewer}});
    assert.equal(controls.headless.checked, !viewer);
    assert.equal(context.runtimeLaunchOptions().viewer, viewer);
  }
});

test('Genesis Headless follows the registered Sim even with a fixed GPU and preserves a draft', () => {
  const {context, controls} = bootControlsHarness();
  const hosts = readyBootHosts();
  hosts[1].gpu_policy.sim = {mode: 'specific', device: '2', selection_scope: 'alpha', viewer: true};
  context.applyRuntimeGpuPolicies(hosts);
  assert.equal(controls['headless'].checked, false);
  controls['headless'].checked = true;
  context.applyRuntimeGpuPolicies(pendingBootHosts(hosts));
  context.applyRuntimeGpuPolicies(hosts);
  assert.equal(controls['headless'].checked, true);
  hosts[1].gpu_policy.sim.selection_scope = 'beta';
  context.applyRuntimeGpuPolicies(hosts);
  assert.equal(controls['headless'].checked, false);
  assert.equal(controls['sim-gpu-device'].disabled, true);
});

function pendingBootHosts(hosts) {
  return hosts.map(({host_id, roles}) => ({host_id, roles, state: 'checking',
    reachable: false, inventory_ready: false}));
}

test('periodic probes keep verified Start and UI GPU controls usable until a real failure', async () => {
  const {context, controls} = bootControlsHarness();
  const hosts = readyBootHosts();
  context.renderRuntimeStatus({available: true, hosts});
  controls['ui-gpu-inherit'].checked = true;
  controls['ui-gpu-device'].value = '1';
  context.updateRuntimeOptions();
  assert.equal(controls['runtime-start'].disabled, false);
  assert.equal(controls['ui-gpu-device'].disabled, false);

  for (let cycle = 0; cycle < 3; cycle++) {
    const pending = new Map();
    context.api = url => url === '/api/runtime/hosts'
      ? Promise.resolve({available: true, hosts: pendingBootHosts(hosts)})
      : new Promise(resolve => pending.set(url, resolve));
    const polling = context.pollRuntimeStatus();
    await new Promise(resolve => setImmediate(resolve));
    assert.equal(controls['runtime-start'].disabled, false, 'pending refresh must not close Start');
    assert.equal(controls['ui-gpu-inherit'].disabled, false);
    assert.equal(controls['ui-gpu-device'].disabled, false);
    pending.get('/api/runtime?host=laptop')({hosts: [hosts[0]]});
    await new Promise(resolve => setImmediate(resolve));
    assert.equal(controls['runtime-start'].disabled, false, 'slow second host must not close Start');
    assert.equal(controls['ui-gpu-device'].disabled, false);
    pending.get('/api/runtime?host=server')({hosts: [hosts[1]]});
    await polling;
    assert.equal(controls['runtime-start'].disabled, false);
    assert.equal(controls['ui-gpu-inherit'].checked, true);
    assert.equal(controls['ui-gpu-device'].value, '1');
    assert.equal(controls['pilot-gpu-inherit'].disabled, true, 'fixed CPU policy stays locked');
  }

  context.renderRuntimeStatus({available: true, hosts: [hosts[0], {...hosts[1],
    state: 'unreachable', reachable: false, inventory_ready: false, gpu_policy: {}}]});
  assert.equal(controls['runtime-start'].disabled, true);
  assert.equal(controls['ui-gpu-device'].disabled, true);
  context.renderRuntimeStatus({available: true, hosts: pendingBootHosts(hosts)});
  assert.equal(controls['runtime-start'].disabled, true, 'pending probe must not undo a known failure');
  context.renderRuntimeStatus({available: true, hosts});
  assert.equal(controls['runtime-start'].disabled, false);
});

test('first probes, topology edits and unavailable status keep Booting locked', () => {
  const {context, controls} = bootControlsHarness();
  const hosts = readyBootHosts();
  context.renderRuntimeStatus({available: true, hosts: pendingBootHosts(hosts)});
  assert.equal(controls['runtime-start'].disabled, true);
  context.renderRuntimeStatus({available: true, hosts});
  assert.equal(controls['runtime-start'].disabled, false);
  context.markWorkflowDirty();
  context.renderRuntimeStatus({available: true, hosts: pendingBootHosts(hosts)});
  assert.equal(controls['runtime-start'].disabled, true);
  assert.equal(controls['ui-gpu-inherit'].disabled, true);
  context.workflowSaved = context.workflowApplied = true;
  context.renderRuntimeStatus({available: true, hosts});
  context.renderRuntimeStatus({available: false, reason: 'status provider unavailable'});
  assert.equal(controls['runtime-start'].disabled, true);
  assert.equal(controls['ui-gpu-inherit'].disabled, true);
});

test('unchanged status leaves GPU selector options in place while the operator chooses', () => {
  const {context, controls} = bootControlsHarness();
  const hosts = readyBootHosts();
  context.renderRuntimeStatus({available: true, hosts});
  controls['ui-gpu-inherit'].checked = true;
  controls['ui-gpu-device'].value = '1';
  const options = [...controls['ui-gpu-device'].options];
  context.renderRuntimeStatus({available: true, hosts});
  assert.equal(controls['ui-gpu-device'].value, '1');
  assert.equal(options.length, 3);
  assert.ok(options.every((option, index) => option === controls['ui-gpu-device'].options[index]),
    'replacing equal options interrupts an open selector');
  hosts[0].gpu_devices.push({index: '3', uuid: 'GPU-new'});
  context.renderRuntimeStatus({available: true, hosts});
  assert.equal(controls['ui-gpu-device'].options.length, 4);
  assert.equal(controls['ui-gpu-device'].value, '1');
});

test('failed startup restores GPU choices but permits correcting them for a retry', () => {
  const {context, controls} = bootControlsHarness();
  context.renderRuntimeStatus({available: true, hosts: readyBootHosts()});
  context.restoreRuntimeOptions({action: 'start', status: 'failed', runtime_options: {
    ui_gpu_inherit: true, ui_gpu_device: '1', sim_gpu_inherit: true, sim_gpu_device: '2',
  }});
  assert.equal(controls['ui-gpu-inherit'].checked, true);
  assert.equal(controls['ui-gpu-inherit'].disabled, false);
  assert.equal(controls['ui-gpu-device'].value, '1');
  assert.equal(controls['ui-gpu-device'].disabled, false);
  for (const status of ['running', 'cancelling', 'completed']) {
    context.restoreRuntimeOptions({action: 'start', status, runtime_options: {ui_gpu_inherit: true}});
    assert.equal(controls['ui-gpu-inherit'].disabled, true, `${status} startup keeps its choices locked`);
  }
});

test('job-log deltas survive rotation, skip idle DOM writes, and reset on a new job', async () => {
  const controls = Object.fromEntries(['job-status', 'job-log', 'runtime-status'].map(
    id => [id, {dataset: {}, textContent: ''}]));
  const writes = [], paths = [];
  Object.defineProperty(controls['job-log'], 'textContent', {set(text) {writes.push(text);}});
  const responses = [
    {logs: ['a', 'b'], log_reset: true, log_count: 2, log_cursor: 'one.2'},
    {logs: [], log_reset: false, log_count: 2, log_cursor: 'one.2'},
    {logs: ['c'], log_reset: false, log_count: 2, log_cursor: 'one.3'},
    {logs: [], log_reset: false, log_count: 2, log_cursor: 'one.3', error: 'failure'},
    {logs: [], log_reset: true, log_count: 0, log_cursor: 'two.0'},
  ];
  const context = vm.createContext({
    byId: id => controls[id], t: key => key, jobPollInFlight: false,
    api: async path => {paths.push(path); return {status: 'running', ...responses.shift()};},
    restoreRuntimeOptions() {}, workflowStepForAction() {}, renderRuntimeJobStatus() {},
    setJobRunning() {}, updateWorkflow() {}, showError(error) {throw error;},
  });
  loadFunction(context, 'pollJob');
  for (let i = 0; i < 5; i++) await context.pollJob();
  assert.deepEqual(writes, ['a\nb', 'b\nc', 'b\nc\nfailure', '']);
  assert.deepEqual(paths, ['/api/job', '/api/job?cursor=one.2', '/api/job?cursor=one.2',
    '/api/job?cursor=one.3', '/api/job?cursor=one.3']);
});

test('GPU lookup error keeps observed roles visible and blocks Start until a successful poll', () => {
  const {context, controls} = bootControlsHarness();
  const hosts = readyBootHosts();
  context.renderRuntimeStatus({available: true, hosts});
  assert.equal(controls['runtime-start'].disabled, false);
  context.renderRuntimeStatus({available: true, hosts: [hosts[0], {...hosts[1],
    roles: ['sim', 'robot'], state: 'degraded', running_roles: ['robot'],
    gpu_policy_error: 'inventory timeout'}]});
  assert.equal(controls['runtime-start'].disabled, true);
  assert.match(controls['runtime-status'].textContent,
    /server: degraded \[sim, robot\] runtime.runningRoles \[robot\].*inventory timeout.*runtime.inventoryRetry/);
  context.renderRuntimeStatus({available: true, hosts});
  assert.equal(controls['runtime-start'].disabled, false);
  assert.doesNotMatch(controls['runtime-status'].textContent, /inventory timeout/);
});

test('process status explains limits of management probes', () => {
  const {context, controls} = bootControlsHarness();
  context.renderRuntimeStatus({available: true, hosts: readyBootHosts()});
  assert.match(controls['runtime-status'].textContent, /runtime.scope/);
});

test('scope describes graph changes, shared release pins and security without exposing SSH fields', () => {
  const context = vm.createContext({t: key => key});
  for (const name of ['scopeSnapshot', 'scopeMessages']) loadFunction(context, name);
  const form = {
    system_id: 'demo', security_profile: 'sros2', dds_graph: {domain_id: 11},
    hosts: [{id: 'edge', dds: {address: 'mock', interface: 'test0'},
      ssh: {host: 'secret-address', identity_file: 'secret-path'},
      units: [{id: 'runtime', install_mode: 'container', release_key: 'a',
        assignments: [{role: 'ui', endpoint_id: 'ui-a'}, {role: 'pilot', endpoint_id: 'pilot-a'}]},
        {id: 'native', install_mode: 'native', assignments: [{role: 'robot', endpoint_id: 'arm'}]}]}],
  };
  const before = context.scopeSnapshot(form);
  const diff = (ssh = false) => Array.from(context.scopeMessages(
    before, context.scopeSnapshot(form), ssh));
  assert.deepEqual(diff(), []);
  assert.ok(!JSON.stringify([...before.hosts]).includes('secret'));
  form.hosts[0].ssh.host = 'new-address';
  assert.deepEqual(diff(true), ['scope.ssh']);
  form.hosts[0].units[0].release_key = 'b';
  assert.deepEqual(diff(), ['edge [pilot, ui] — scope.release']);
  form.hosts[0].units[0].release_key = 'a';
  form.hosts[0].dds.interface = 'other';
  assert.deepEqual(diff(), ['scope.graph']);
  form.hosts[0].dds.interface = 'test0';
  form.security_profile = 'trusted-network';
  assert.deepEqual(diff(), ['scope.security']);
  form.hosts[0].units[1].assignments[0].endpoint_id = 'arm-b';
  assert.deepEqual(diff(), ['scope.security', 'scope.graph']);
  form.system_id = 'other';
  assert.ok(diff().includes('scope.system'));
});


test('launch scope compares effective options to the matching host registration', () => {
  const {context, controls} = bootControlsHarness();
  for (const name of ['runtimeLaunchOptions', 'bootScopeMessages']) loadFunction(context, name);
  const hosts = readyBootHosts();
  const policy = hosts[1].gpu_policy.sim;
  Object.assign(policy, {selected_mode: 'specific', selected_device: '2', viewer: false,
    selection_scope: '["test", "server", "runtime", "uuid"]'});
  const unit = {id: 'runtime', install_uuid: 'uuid', install_mode: 'container', assignments: [{role: 'sim'}]};
  const form = {system_id: 'test', hosts: [{id: 'server', units: [unit]}]};
  const diff = () => Array.from(context.bootScopeMessages(form));
  context.renderRuntimeStatus({available: true, hosts});
  assert.deepEqual(diff(), []);
  controls['sim-gpu-inherit'].checked = false;
  controls['headless'].checked = false;
  const edits = ['server [sim] GPU 2 → CPU, Genesis Headless ON → OFF — scope.boot'];
  assert.deepEqual(diff(), edits);
  context.applyRuntimeGpuPolicies(pendingBootHosts(hosts));
  assert.deepEqual(diff(), edits);
  form.system_id = 'other';
  assert.deepEqual(diff(), []);
  form.system_id = 'test';
  unit.install_uuid = 'replacement';
  assert.deepEqual(diff(), []);
  unit.install_uuid = 'uuid';
  form.hosts[0].id = 'elsewhere';
  assert.deepEqual(diff(), []);
  form.hosts[0].id = 'server';
  controls['sim-gpu-inherit'].checked = true;
  controls['headless'].checked = true;
  assert.deepEqual(diff(), []);
  controls['sim-gpu-device'].value = '';
  assert.deepEqual(diff(), ['server [sim] GPU 2 → boot.gpu.free — scope.boot']);
  policy.selected_mode = 'inherit';
  context.renderRuntimeStatus({available: true, hosts});
  assert.deepEqual(diff(), []);
});

test('failed management lookup invalidates the displayed launch comparison', () => {
  const {context, controls} = bootControlsHarness();
  const form = {system_id: 'test', hosts: [{id: 'server', units: [
    {id: 'runtime', install_mode: 'container', assignments: [{role: 'sim'}]},
  ]}]};
  controls['change-scope'] = {textContent: ''};
  for (const name of ['scopeSnapshot', 'scopeMessages', 'bootScopeMessages',
    'runtimeLaunchOptions', 'renderChangeScope']) loadFunction(context, name);
  context.topologyFromForm = () => form;
  context.initialScope = context.scopeSnapshot(form);
  context.sshEdited = false;
  const hosts = readyBootHosts();
  context.renderRuntimeStatus({available: true, hosts});
  controls['headless'].checked = false;
  context.renderChangeScope();
  assert.match(controls['change-scope'].textContent, /server \[sim\] Genesis Headless ON → OFF/);
  context.renderRuntimeStatus({available: false});
  assert.equal(controls['change-scope'].textContent, 'scope.unverified');
  context.renderRuntimeStatus({available: true, hosts});
  controls['headless'].checked = true;
  context.renderChangeScope();
  assert.equal(controls['change-scope'].textContent, 'scope.unchanged');
});

test('version preview uses the saved system and never submits an edited system id', () => {
  const calls = [];
  const controls = {
    'version-panel': {dataset: {system: 'demo', loaded: 'demo', branch: 'main'}},
    'system-id': {value: 'demo'}, 'version-sha': {value: 'ff40'}, 'version-plan': {},
  };
  const context = vm.createContext({
    byId: id => controls[id], t: key => key,
    startJob(action, body) { calls.push([action, body.system_id, body.sha, body.plan]); },
    window: {confirm: () => false},
  });
  loadFunction(context, 'versionRequest');
  const request = {dataset: {version: 'overwrite'}, hasAttribute: () => true};
  context.versionRequest(request);
  assert.deepEqual(calls, [['overwrite', 'demo', 'ff40', true]]);
  assert.throws(() => context.versionRequest({...request, hasAttribute: () => false}), /version.previewRequired/);
  assert.equal(calls.length, 1);
  controls['system-id'].value = 'other';
  assert.throws(() => context.versionRequest(request), /version.save/);
});

test('explicit host versions distinguish unknown from stopped and ignore a stale probe', async () => {
  const replies = [];
  const controls = {'version-panel': {dataset:{system:'main', loaded:'main'}},
    'version-hosts': {}, 'version-probe': {}};
  const context = vm.createContext({
    versionRead: 1, byId: id => controls[id], t: key => key,
    api: path => { assert.equal(path, '/api/versions/hosts'); return new Promise(r => replies.push(r)); },
  });
  loadFunction(context, 'probeHostVersions');
  const probe = context.probeHostVersions();
  replies.shift()({system_id:'main', hosts:{
    operator:{state:'stopped',registered:'git-' + 'b'.repeat(40)},
    compute:{state:'unknown'}, pilot:{state:'partial',running:'git-' + 'a'.repeat(40),running_roles:['pilot']},
  }});
  await probe;
  const output = controls['version-hosts'];
  assert.match(output.textContent, /operator.*bbbbbbbbbbbb.*stopped/);
  assert.match(output.textContent, /compute.*unknown/);
  assert.match(output.textContent, /partial.*aaaaaaaaaaaa.*pilot/);
  const stale = context.probeHostVersions();
  context.versionRead++;
  output.textContent = 'other';
  replies.shift()({system_id:'main', hosts:{}});
  await stale;
  assert.equal(output.textContent, 'other');
});

test('late version reads do not overwrite the refreshed branch', async () => {
  const replies = [];
  const controls = Object.fromEntries(['version-branch', 'version-selected', 'version-pending',
    'version-previous', 'version-current', 'version-exclude', 'version-recovery', 'version-plan',
    'version-running', 'version-frozen', 'version-error', 'version-success', 'version-hosts',
    'version-probe', 'version-frozen-sha', 'version-fill-frozen'].map(id => [id, {dataset: {}}]));
  controls['version-panel'] = {dataset: {system: 'demo'}, open: true};
  const context = vm.createContext({
    versionRead: 0, byId: id => controls[id], updateWorkflow() {}, t: key => key,
    api: () => new Promise(resolve => replies.push(resolve)),
  });
  loadFunction(context, 'refreshVersions');
  const old = context.refreshVersions(), fresh = context.refreshVersions();
  replies.pop()({system_id: 'demo', branch: 'feature/new-ik', selected: '1'.repeat(40)});
  await fresh;
  replies.pop()({system_id: 'demo', branch: 'main'});
  await old;
  assert.equal(controls['version-branch'].value, 'feature/new-ik');
  assert.equal(controls['version-selected'].title, '1'.repeat(40));
});

test('version confirmation binds the full planned SHA and review to this branch', () => {
  const prompts = [], sent = [];
  const controls = {
    'version-panel': {dataset: {system: 'demo', loaded: 'demo', branch: 'main'}},
    'system-id': {value: 'demo'}, 'version-branch': {value: 'main'}, 'version-plan': {},
  };
  const context = vm.createContext({
    byId: id => controls[id], t: key => key, startJob: (_, body) => sent.push(body),
    window: {confirm: text => {prompts.push(text); return true;}},
  });
  for (const name of ['showVersionPlan', 'versionRequest']) loadFunction(context, name);
  const plan = {system: 'demo', action: 'update', branch: 'main', sha: 'f'.repeat(40),
    review: '0'.repeat(64), changes: ['sim'], running: [], blocked: []};
  const button = {dataset: {version: 'update'}, hasAttribute: () => false};
  context.showVersionPlan({...plan, branch: 'hotfix'});
  assert.throws(() => context.versionRequest(button), /version.previewRequired/);
  context.showVersionPlan(plan);
  assert.match(controls['version-plan'].textContent, /sim/);
  controls['version-branch'].value = 'other';
  assert.throws(() => context.versionRequest(button), /version.previewRequired/);
  controls['version-branch'].value = 'main';
  context.versionRequest(button);
  assert.deepEqual(prompts.length, 1);
  assert.ok(prompts[0].includes(plan.sha));
  assert.equal(sent[0].review, plan.review);
  assert.throws(() => context.versionRequest(button), /version.previewRequired/);
});

test('reloaded manager reconnects to a running job and bounds failed status retries', async () => {
  const controls = Object.fromEntries(['job-status', 'job-log', 'job-reconnect', 'version-panel'].map(
    id => [id, {dataset: {}, textContent: ''}]));
  const intervals = [], waits = [], requests = [], errors = [], running = [];
  const context = vm.createContext({
    byId: id => controls[id], t: key => key, jobPollInFlight: false, pollTimer: null,
    api: async (path, options) => {
      requests.push([path, options]);
      if (requests.length > 1) throw new Error('disconnected');
      return {status: 'running', action: 'update', logs: [], elapsed_s: 125};
    },
    window: {
      clearInterval() {}, setInterval(fn, ms) {intervals.push(ms); return 1;},
      setTimeout(fn, ms) {waits.push(ms); return 2;},
    },
    restoreRuntimeOptions() {}, workflowStepForAction() {}, renderRuntimeJobStatus() {},
    setJobRunning(flag) {running.push(flag);}, updateWorkflow() {}, showError(error) {errors.push(error);},
  });
  loadFunction(context, 'pollJob');
  await context.pollJob();
  assert.deepEqual(intervals, [500]);
  assert.match(controls['job-status'].textContent, /2m 5s/);
  assert.equal(controls['version-panel'].dataset.submitted, 'true');
  for (let i = 0; i < 4; i++) await context.pollJob();
  assert.deepEqual(waits, [1000, 2000, 4000]);
  assert.equal(context.pollTimer, null);
  assert.equal(controls['job-reconnect'].hidden, false);
  assert.ok(running.every(Boolean));
  assert.equal(errors.length, 1);
  assert.ok(requests.every(([path, options]) => path === '/api/job' && !options));
});
