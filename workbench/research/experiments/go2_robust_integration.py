"""Immutable G schedules for handover, restored pivots and an installed live task.

Nothing in this module submits a run, starts an application or loads a policy.
The caller attaches the single frozen controller bundle and independent logging.
"""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path

from ..analysis.go2_robust_acceptance_registry import checked_path, digest, read, require
from .go2_repair_evaluation import controller
from .go2_robust_reserve_cases import velocity
from .go2_robust_routes import fixed_support


SOLO = {
    'solo_manual': '7ae9e8e164c9b517e035c5e6d026474c9d54cedeb1d71d0cbbb9a1291566d991',
    'solo_novel': 'bd9fe8fa0634e1ab93d292449ae566356f7ed1fa4a100523269cd3de8beecbf5',
}
INITIAL = '39039f0756b9934de443e0ccbdbcb8fc8592bc3825c2308df8f077d8b238a026'
MEASURED = 'b17d576d02645f402ca8e955201b5b706dee09344537b1cb9607887671b88561'
GPU = 'GPU-bad354e5-f275-d990-caab-8aa0025827d1'
TRANSFER_ROLES = ('candidate','mixed','hybrid','MPPI')
PIVOT_ROLES = ('candidate','hold','reject','handoff')
PIVOT_BASELINES = ('direct','gated','delayed')
TRIAL_FIELDS = ('profile','key','seed','mu','n','edges','tail')


def _item(name, group, condition, roles):
    return dict(id=name, split='G', group=group, key=condition['key'], condition=condition,
                roles=list(roles))


def _transfer(c, group):
    name = 'G-{profile}-{key}-{seed}'.format(**c)
    return _item(name, group, {k:c[k] for k in TRIAL_FIELDS}, TRANSFER_ROLES)


def handover_faults():
    """Protocol controls reuse the previous short request schedules outside G."""
    schedules = [('cancel',[210,215,225,310],410), ('expiry',[210],264), ('failure',[210,310],410)]
    return [dict(id=f'G-stress-{p}-{key}', split='stress', group='stress', key=key,roles=['hybrid'],
                 condition=dict(profile=p,key=key,seed=1214001,mu=1.,n=n,edges=list(edges),tail=220))
            for p, edges, n in schedules for key in ('WQ','SE')]


def cases(prior, *, initial='integration/snapshot.npz', measured='integration/entry.npz'):
    """Resolve the previous 16 paired schedules and the two exact source postures."""
    root = Path(prior)
    result = []
    for file, sha in SOLO.items():
        inputs = read(checked_path(root, 'sealed/'+file+'.json', sha))
        result.extend(_transfer(c,'transfer') for c in inputs)
    # Same novel2/novel4 clocks as before. Independently change the friction
    # and MPPI seed within each matched four-role set, never just a label.
    for i, (key, mu, edges) in enumerate([
        ('WQ',.964743,[211,321]), ('SE',1.045217,[211,321]),
        ('WQ',1.031427,[211,266,321,376]), ('SE',.946813,[211,266,321,376])]):
        result.append(_transfer(dict(profile='fresh'+str(len(edges)),key=key,mu=mu,
                                     seed=1216441+i,n=450,tail=220,edges=edges),'transfer_novel'))
    checked_path(root,'d100/snapshot.npz',INITIAL)
    checked_path(root,'livepair/d100/entry.npz',MEASURED)
    for label, motion, mu, seeds in (('control',817,1.,(42,43,44)),
                                     ('new1',809,1.035,(45,46)), ('new2',825,.965,(45,46))):
        control = label=='control'
        for seed in seeds:
            c = dict(key='E', seed=seed, motion=motion, initial=initial, friction=.8*mu,
                     initial_sha256=INITIAL, mu=mu)
            result.append(_item(f'G-pivot-{label}-{seed}','pivot_control' if control else 'pivot_new',
                                c,PIVOT_ROLES+PIVOT_BASELINES if control else PIVOT_ROLES))
    for i, mu in enumerate([1.,.97931,1.02445]):
        c = dict(key='E',seed=42,motion=817,initial=measured,initial_sha256=MEASURED,
                 friction=.8*mu,mu=mu)
        result.append(_item(f'G-pivot-k7157-{i}','pivot_restore',c,('candidate','original')))
    task = dict(key='E',fixture_asset='cylinder_100mm.obj',fixture_sim_placement_only=[.92,0.,.55],
                seed=42,gpu_uuid=GPU,system_id='invhug14')
    result.append(_item('G-D100-installed','auto',task,('candidate','off')))
    require(len({x['id'] for x in result})==len(result)==31,'integration inventory')
    return result


def validate_registration(prior, items, diagnostics):
    """Permit alternate staged file locations, never a different entry state."""
    items = [item for item in items if item['split']=='G']
    require(any(x['group']=='pivot_control' for x in items) and
            any(x['group']=='pivot_restore' for x in items), 'missing pivot inputs')
    def source(group):
        return next(x['condition']['initial'] for x in items if x['group']==group)
    expected = cases(prior,initial=source('pivot_control'),measured=source('pivot_restore'))
    project = lambda rows: {r['id']:{k:r[k] for k in ('split','group','key','roles','condition')}
                            for r in rows}
    require(len(items)==len(expected) and digest(project(items))==digest(project(expected)),
            'changed G input, role or physical clock')
    require(diagnostics==handover_faults(), 'missing or changed stress protocol')


def trial_input(item, role, *, hybrid='bearing'):
    """Build a runner input without altering clocks or condition identifiers."""
    require(role in item['roles'], 'unregistered G role')
    c, group = deepcopy(item['condition']), item['group']
    name = item['id']+'--'+role
    if group=='auto':
        return dict(c,name=name,enabled=role=='candidate')
    if group.startswith('pivot_'):
        mode = 'repair' if role in ('candidate','original') else role
        return dict(c,name=name,path=mode,original_route=role=='original',film=True,
                    entry_digest=c['initial_sha256'] if group=='pivot_restore' else None)
    require(group in ('transfer','transfer_novel','stress'), 'unknown G group')
    c.update(name=name,film=True)
    if role=='candidate':
        c.update(group='handover',boot=True,
                 switch=[[k,velocity(c['key'] if i%2 else c['key'][0])] for i,k in enumerate(c['edges'])])
        return fixed_support(controller(c, 'D2', None))
    mode = {'mixed':'mixed','MPPI':'mpc','hybrid':hybrid}[role]
    require(role!='hybrid' or mode not in ('mpc','mixed','retained','D2'), 'unforced hybrid')
    return dict(c,path=mode,brake=dict(mode='transfer',power=4.5) if c['key']=='WQ' else 'transfer')
