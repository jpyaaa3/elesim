"""G paired transfers, legacy controls and separate fault-injection evidence."""
from __future__ import annotations

import numpy as np

from .go2_repair_pivot import reference_check
from .go2_repair_transfer import analyze, load, stats
from .go2_repair_transfer_compare import historical
from .go2_robust_acceptance_registry import Evidence, checked_path, digest, fingerprint, read, require
from ..experiments.go2_robust_integration import PIVOT_BASELINES, TRANSFER_ROLES, handover_faults


REFERENCE = {
    'transfer': (24, '206e71a3c433d6f138786c774963f03d1317f855884f936e03bfd4c114b278ed'),
    'pivot': (10, 'f728d498d38ee831c84a2d39ad684bce2bca319daa5afcbecacea3ebc1ce47dc'),
}


def _legacy(root, kind):
    directory = root.parent/'go2-compound-rl-1215g1/d100/results'
    hashes = {p.name:fingerprint(p) for p in directory.glob(kind+'-*.npz')}
    require((len(hashes),digest(hashes))==REFERENCE[kind], 'changed historical controls '+kind)
    return directory


def _slot(ctx, case, role, files):
    slot = case['id'],role
    status = ctx.scores[slot]
    require(status['status'] in ('PASS','FAIL'), 'missing integration evidence '+case['id'])
    path = ctx.paths[slot]
    files[str(path.relative_to(ctx.root))] = status['sha256']
    return path


def manual_replay24(ctx):
    old = _legacy(ctx.root,'transfer')
    files, comparisons = {}, {}
    for c in ctx.plan['cases']:
        s = c['condition']
        if c['split']!='G' or c['group']!='transfer' or s['profile'] not in ('two','four','original'):
            continue
        for role, branch in (('MPPI','mpc'),('mixed','mixed')):
            trial = _slot(ctx,c,role,files)
            name = 'transfer-{profile}-{key}-{seed}-'.format(**s)+branch+'.npz'
            comparisons[name] = historical(load(old/name),load(trial))
    require(len(comparisons)==len(files)==24,'incomplete historical manual schedule')
    return Evidence(all(row['exact'] for row in comparisons.values()), files, comparisons)


def pivot_replay10(ctx):
    old = _legacy(ctx.root,'pivot')
    files, comparisons = {}, {}
    for c in ctx.plan['cases']:
        if c['split']!='G' or c['group']!='pivot_control':
            continue
        roles = PIVOT_BASELINES+(('hold',) if c['condition']['seed']==42 else ())
        for role in roles:
            path = _slot(ctx,c,role,files)
            with np.load(path,allow_pickle=False) as z:
                try:
                    result = reference_check(path,z,old)
                except AssertionError:
                    result = dict(name=path.stem, matched=0)
            require(result is not None,'no matching reference '+path.stem)
            comparisons[path.stem] = result
    require(len(comparisons)==len(files)==10,'incomplete historical pivot coverage')
    return Evidence(all(row['matched']==35 for row in comparisons.values()), files, comparisons)


def _solver(a):
    require(np.array_equal(a['solver_spec'],[4096,4,.02,12]),'changed solver quality')
    require('history' in a and 'packet_error' in a and 'extra_ms' in a,
            'missing handover observations')
    src,w = a['source'],a['write']
    t = np.arange(len(src))
    require(np.all(src[:,4]<=t) and np.isin(w[:,1],[0,1]).all() and (w[:,0]==1).all(),
            'future solution or missing owner')
    back = a['change'] & (a['owner']==1) & (t<a['case']['n'])
    sent = np.diff(w[:,5],prepend=0)>0
    received = np.diff(src[:,3],prepend=-1)>0
    current = sent & received & (src[:,4]==t) & (w[:,1]==0)
    return [int(i) for i in np.flatnonzero(back & ~current)]


def clock_evidence(a, role):
    """Keep measured control, physical step and recorder-included clocks distinct."""
    k = a['k']
    c = a['case']
    stale = _solver(a) if role!='candidate' else []
    status, events, _ = analyze(a)
    require('wall' in a and np.isfinite(a['wall']) and float(a['wall'])>0.,
            'missing physical wall clock')
    steps = np.arange(k)
    moving = steps<c['n']
    requests = np.isin(steps,c['edges'])
    change = moving & a['change']
    submitted = np.diff(a['write'][:,5],prepend=0)>0
    start = np.zeros(k,dtype=bool)
    for event in events:
        if 'owner_tick' in event:
            start[event['request_tick']:event['owner_tick']] = True
    windows = dict(cold=steps==0,cruise=moving & (steps>0) & ~change & ~requests,
                   release=~moving,request=requests,waiting=start,transfer=change,
                   overlap=(a['infer']>0) & submitted, first_mppi=change & (a['owner']==1),
                   before_mppi=np.isin(steps+1,np.flatnonzero(change & (a['owner']==1))),
                   total=steps>=0)
    whole = 'cycle_ms' if role=='candidate' else 'instrumented'
    clocks = {name:{key:stats(a[key],mask) for key in ('control','tick',whole)}
              for name,mask in windows.items()}
    edges = []
    for e in events:
        row = {key:e.get(key) for key in ('request_tick','target','status','owner_tick','wait_ms',
               'response_ms','jump_nm','leading_pair','source_first','first_with_physics_ms',
               'waiting_ms','infer_wait','submit_wait','first_active_actor_delay_ms')}
        if row['owner_tick'] is not None:
            i = row['owner_tick']
            row.update(previous_ms=float(a['tick'][i-1]),observer_ms=float(a[whole][i]),
                       loads_n=a['rows'][i,10:14].tolist())
        edges.append(row)
    failure = bool(role=='hybrid' and (stale or not status['motion_ok'] or
                   status['live']!=len(c['edges']) or status['first_mppi']!=len(c['edges'])//2
                   or status['first_tick_over10']))
    return dict(ticks=k,wall_s=float(a['wall']),clocks=clocks,events=edges,
                complete=status['complete'],unverified_return=stale,failed=failure)


def handover_cost(ctx):
    files, pairs = {}, {}
    for c in ctx.plan['cases']:
        if c['split']!='G' or c['group'] not in ('transfer','transfer_novel'):
            continue
        trials = {r:load(_slot(ctx,c,r,files)) for r in TRANSFER_ROLES}
        clocks = {r:clock_evidence(a,r) for r,a in trials.items()}
        span = min(a['k'] for a in trials.values())
        # Never pool full-horizon costs with a control which aborted earlier.
        for role, data in trials.items():
            clocks[role]['matched_prefix'] = {
                key:stats(data[key],np.arange(data['k'])<span) for key in ('control','tick')}
        pairs[c['id']] = clocks
    require(len(pairs)==20 and len(files)==80,'missing matched timing evidence')
    return Evidence(not any(p['hybrid']['failed'] for p in pairs.values()),files,pairs)


def handover_faults_audit(ctx):
    """Faults verify the same hybrid, never count as motion wins."""
    from .go2_robust_acceptance import verify_record
    from .go2_robust_acceptance_special import _common

    index = ctx.root/'acceptance/handover_faults.json'
    records = read(index)
    items = {c['id']:c for c in handover_faults()}
    require(len(records)==len(items) and {r['id'] for r in records}==items.keys(),
            'missing stress controls')
    paths = {r['path'] for r in records}
    require(len(paths)==6 and not any(ctx.root/p in ctx.paths.values() for p in paths),
            'stress evidence reused')
    files = {'acceptance/handover_faults.json':fingerprint(index)}
    checks = {}
    with np.load(ctx.root/ctx.freeze['stand'],allow_pickle=False) as z:
        stand=dict(z)
    for record in records:
        c = items[record['id']]
        require(record['role']=='hybrid','stress requires same hybrid policy')
        path = checked_path(ctx.root,record['path'],record['sha256'])
        files[record['path']] = record['sha256']
        with np.load(path,allow_pickle=False) as z:
            verify_record(z,record,c,ctx)
        data = load(path)
        _common(data,data['case'],c['condition'],stand,('profile','edges','n','tail','key'))
        stale = _solver(data)
        s, _, _ = analyze(data)
        injected = c['condition']['profile']=='failure'
        valid = s['diagnostic_ok'] and (stale==[s['injected']] if injected else not stale)
        checks[c['id']] = dict(protocol=s['protocol_ok'], passed=bool(valid),
                               fault=s['fault'],stale_or_rejected=stale, no_solution=s['failures'],
                               expired=s['expired'], live=s['live'], home=s['home100'])
    return Evidence(all(c['passed'] for c in checks.values()),files,checks)
