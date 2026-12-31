"""Offline D50–250 lookup. Measured results never select a control law.

resolve uses the estimated solver centre in mm, with q3/q4 reported as total
degrees. The returned path uses m, rad, rad/node, rad/node. The default gate
requires the same bytes to pass fixed and planted physical replay and the
body guard. A research caller can request untested candidates explicitly.
"""
from copy import deepcopy
from functools import lru_cache
from pathlib import Path
import numpy as np

from . import geometry as g
from .library import command_hash
from .wide_core import Planner, caps
from .wide_design import strategy, DIRECTIONS, RADII
from .wide_geo_contacts import contact_pair
from .wide_geometry import read, digest

ROOT = Path(__file__).resolve().parents[3]/'evidence/generated/hug-wide-20261216/library'
SCHEMA = 'elesim-wide-hug-v1'
REFERENCE_FILES = ('geometry/kernel.js', 'chart-tight/summary.json', 'chart-extended/summary.json',
                   'bank/banks.json', 'bank/d100.npz', 'bank/d150.npz')


def load_layer_commands(path, d, rows):
    """Require an identical replay gate in the direct NPZ and JSON interfaces."""
    with np.load(path, allow_pickle=False) as archive:
        if not {'diameter_mm', 'xy_mm', 'verified', 'commands'} <= set(archive.files):
            raise ValueError('Incomplete command bundle')
        if not np.array_equal(archive['diameter_mm'], d):
            raise ValueError('Diameter evidence mismatch')
        if not np.array_equal(archive['xy_mm'], [row['xy_mm'] for row in rows]):
            raise ValueError('XY evidence mismatch')
        flags = archive['verified']
        if flags.dtype.kind != 'b' or not np.array_equal(flags, [row['verified'] for row in rows]):
            raise ValueError('Verification evidence mismatch')
        commands = archive['commands']
    if commands.shape != (len(rows), 2001, 4) or not np.isfinite(commands).all():
        raise ValueError('Unexpected command array')
    for path_row, row in zip(commands, rows, strict=True):
        if command_hash(path_row) != row['commands_sha256']:
            raise ValueError('Command evidence mismatch')
        pair = row['evidence']
        if set(pair) != {'fixed', 'planted'}:
            raise ValueError('Expected fixed and planted evidence')
        for mode, record in pair.items():
            if (record['mode'] != mode
                    or any(type(record[flag]) is not bool for flag in
                           ('success', 'would_abort', 'accepted', 'initial_overlap', 'capture'))
                    or record['success'] is not (record['reason'] == 'success')
                    or record['accepted'] is not (record['success'] and not record['would_abort'])
                    or record['capture'] is not (record['accepted'] and not record['initial_overlap'])):
                raise ValueError('Inconsistent replay gates')
        if row['verified'] is not all(record['capture'] for record in pair.values()):
            raise ValueError('Verification differs from paired evidence')
    return commands


def reference_info(planner, d, contact, w, cmd):
    family = strategy(d)
    info = {'rule':family}
    if family == 'tip_side':
        from .wide_small_refined import rule
        a,_ = planner.src.commands(w)
        info['mode'] = rule(d,a,planner.kernel,w,contact['q_deg'],contact)[0]
    if family == 'relief':
        info['bend_floors_deg'] = list(caps(d,planner.kernel))
    if family in ('brace','delay_roll','stop_drift'):
        t = (d-100.)/50.
        info.update(lift_q3_residual_deg=-24*t*(1-t), time_warp='bank contact landmarks')
        if family=='delay_roll':
            info.update(roll_delay_ticks=6.*(105.-d)/5.)
        if family=='stop_drift':
            info.update(hold_roll_and_proximal_tick=1040,
                        hold_amount=1.-abs(d-110.)/5.)
    if family in ('base','support','intercept'):
        from .wide_core import support_deg
        info['preload_deg'] = 7.5
        info['release_residual_deg'] = float(support_deg(d)) if family=='support' else 0.
        if family=='intercept':
            from .wide_intercept import adjustments
            adj=adjustments(d,contact['xy_mm'])
            info.update(early_roll_offset_deg=adj['roll'], release_residual_deg=adj['preload'])
    if family in ('d100','tip_side','relief'):
        f = 0.
    elif family in ('phase','brace','delay_roll','stop_drift'):
        f = (d-100.)/50.
    elif family in ('base','d150','support','intercept'):
        f = 1.
    else:
        from .wide_rules import provenance
        f, details = provenance(family,d,contact,w)
        info.update(details)
    info['terminal_command_deg'] = (np.rad2deg(cmd[-1,2:])*5).tolist()
    info['roll_min_deg'] = float(np.rad2deg(cmd[:,1].min()))
    info['linear_travel_mm'] = float(np.abs(np.diff(cmd[:,0])).sum()*1000)
    refs = []
    if f is not None:
        for bank,portion in zip(planner.src.banks,(1.-f,f),strict=True):
            for ident,weight in zip(bank['case_ids'],w,strict=True):
                if portion*weight > 0:
                    refs.append(dict(id=ident, diameter_mm=bank['diameter_mm'],weight=float(portion*weight)))
    return dict(strategy=info.get('mode', family), family=family, corrections=info,
                used_diameters_mm=sorted({r['diameter_mm'] for r in refs}), references=refs,
                weights=list(map(float,w)))


def _contacts(c,d):
    pts,n,_,_,_ = contact_pair([c],d)
    return dict(c,points_mm=pts[0].tolist(),normal_xy=n[0].tolist(),
                proximal='seg1',distal='seg2/effector',source='static geometry')


def sampled_tolerance(rows):
    """Summarize only observed consecutive successes anchored at zero."""
    by_mode={}
    for mode in ('fixed','planted'):
        samples = [r for r in rows if r['mode']==mode]
        if not samples:
            continue
        base = [r for r in samples if r['radius']==0 and r['dD']==0]
        if len(base)>1 or (not base and any(r['dD']==0 for r in samples)):
            raise ValueError('Expected a unique nominal origin')
        ok=base[0]['capture'] if base else None
        by_angle={}
        for angle in sorted({r['direction'] for r in samples if r['radius'] and not r['dD']}):
            line=sorted((r for r in samples if r['direction']==angle and r['radius'] and not r['dD']),
                        key=lambda r:r['radius'])
            reach=0
            for expected,r in zip(RADII,line):
                if not ok or not r['capture'] or r['radius']!=expected:
                    break
                reach=r['radius']
            by_angle[str(angle)]=reach
        by_mode[mode]=dict(nominal=ok,xy_sampled_mm=by_angle,
                           weakest_sampled_mm=min(by_angle.values())
                           if set(by_angle)==set(map(str,DIRECTIONS)) else None,
                           signed_tests=samples, continuous_guarantee=False)
    return by_mode


class WideLibrary:
    def __init__(self, directory=ROOT):
        self.root=Path(directory)
        index=read(self.root/'index.json')
        if (index['schema'] != SCHEMA or index['solver_profile']!=digest(g.POLICY/'manifest.json')
                or index['model_sha256']!=g.MANIFEST['required_physics']['model_sha256']):
            raise ValueError('Unsupported bundle or changed physics profile')
        if not set(REFERENCE_FILES) <= index['reference'].keys():
            raise ValueError('Incomplete reference manifest')
        for name,expected in index['reference'].items():
            path=(self.root/'reference'/name).resolve()
            if not path.is_relative_to((self.root/'reference').resolve()) or digest(path)!=expected:
                raise ValueError(f'Unexpected reference content: {name}')
        self.planner=Planner(self.root/'reference')
        self.layers = {float(d):v for d,v in index['layers'].items()}
        self.signed={}
        if 'signed_sha256' in index:
            path=self.root/'signed.json'
            if digest(path)!=index['signed_sha256']:
                raise ValueError('Changed signed-probe evidence')
            self.signed={float(d):v for d,v in read(path).items()}

    @lru_cache(maxsize=8)
    def _layer(self,d):
        if d not in self.layers:
            return [],None
        entry=self.layers[d]
        path=self.root/f'd{d:g}.json'
        if digest(path)!=entry['meta_sha256'] or digest(path.with_suffix('.npz'))!=entry['npz_sha256']:
            raise ValueError(f'Changed D{d:g} evidence')
        layer=read(path)
        rows=layer['rows']
        if (layer['diameter_mm'] != d or layer['split'] != entry['split']
                or len(rows) != entry['requested'] or sum(row['verified'] for row in rows) != entry['verified']):
            raise ValueError('Layer differs from the catalogue index')
        return rows, load_layer_commands(path.with_suffix('.npz'), d, rows)

    def _query(self,xy,d,hits,valid,verified_only):
        stat=self.layers.get(d)
        out=dict(available=False,verified=False,commands=None,diameter_mm=d,xy_mm=list(xy),
                 geometric_validity=bool(hits),simulation_only=True,dt_s=.01,validation='unverified',
                 diameter_status=stat['status'] if stat else 'not_sampled',
                 split=stat['split'] if stat else None,
                 tolerance=None, evidence=None, axes=('linear_m','roll_rad','q3_rad_per_node','q4_rad_per_node'))
        if not hits:
            return dict(out,reason='no_admissible_contact_found')
        if len(valid)!=1:
            return dict(out,reason='ambiguous_contact' if valid else 'outside_chart',contacts=hits)
        contact,w=valid[0]
        out.update(q_deg=contact['q_deg'],contact=_contacts(contact,d))
        rows,paths=self._layer(d)
        matches=[(i,r) for i,r in enumerate(rows) if np.linalg.norm(np.subtract(r['xy_mm'],xy)) < 1e-7
                 and np.linalg.norm(np.subtract(r['q_deg'],contact['q_deg']))<1e-7
                 and r['feature']==contact['feature'] and r['root']==contact['root']]
        if len(matches)>1:
            return dict(out,reason='ambiguous_replay')
        if matches:
            i,stored=matches[0]
            # A caller may annotate the returned evidence. Keep the cached
            # coordinates, gates, probes and provenance independent of edits.
            row=deepcopy(stored)
            cmd=paths[i].copy()
            out.update(row['provenance'],q_deg=row['q_deg'],commands_sha256=row['commands_sha256'],
                       evidence=row['evidence'],tolerance=sampled_tolerance(row['probes']),
                       validation='exact_replay',verified=row['verified'])
            if not row['verified']:
                return dict(out,reason=row['reason'])
        else:
            # The two-mm diameter perturbations were replayed with an
            # off-grid estimate. The nominal scene at that estimate was
            # never run. Recover the precise input of the signed probes
            # while keeping the nominal command unverified.
            signed=[p for p in getattr(self,'signed',{}).get(d,())
                    if np.linalg.norm(np.subtract(p['contact']['xy_mm'],xy))<1e-7
                    and np.linalg.norm(np.subtract(p['contact']['q_deg'],contact['q_deg']))<1e-7
                    and all(p['contact'][k]==contact[k] for k in ('feature','root'))]
            if len(signed)>1:
                return dict(out,reason='ambiguous_probe')
            if signed:
                stored=deepcopy(signed[0])
                contact,w=stored['contact'],stored['weights']
                out.update(tolerance=sampled_tolerance(stored['probes']),
                           diameter_status='perturbations_only')
            try:
                choice=strategy(d)
                cmd=self.planner.methods(d,contact,w,choice)[choice]
                if isinstance(cmd,str):
                    return dict(out,reason=cmd)
                out.update(reference_info(self.planner,d,contact,w,cmd),commands_sha256=command_hash(cmd))
                if signed and out['commands_sha256']!=signed[0]['commands_sha256']:
                    return dict(out,reason='signed_command_changed',tolerance=None)
            except ValueError as exc:
                return dict(out,reason=str(exc))
            if verified_only:
                return dict(out,reason='no_exact_replay')
            out['validation']='research_candidate'
        return dict(out,commands=cmd,available=True,reason='verified' if matches else 'unverified_candidate')

    def resolve_many(self,xy_mm,diameter_mm,*,verified_only=True):
        xy=np.asarray(xy_mm,dtype=float)
        if xy.ndim!=2 or xy.shape[1]!=2:
            raise ValueError('Use an N by 2 array')
        d=float(diameter_mm)
        good=np.isfinite(xy).all(axis=1) & (50 <= d <= 250)
        result=[None]*len(xy)
        for i in np.flatnonzero(~good):
            result[i]=dict(available=False,verified=False,geometric_validity=None,commands=None,
                           diameter_status='unsupported',validation='unverified',simulation_only=True,
                           reason='nonfinite_input' if not np.isfinite([*xy[i],d]).all() else 'outside_D50_D250')
        if good.any():
            solved=self.planner.invert(d,xy[good].tolist())
            for i,(hits,valid) in zip(np.flatnonzero(good),solved,strict=True):
                result[i]=self._query(xy[i],d,hits,valid,verified_only)
        return result

    def resolve(self,x_mm,y_mm,diameter_mm,*,verified_only=True):
        return self.resolve_many([[x_mm,y_mm]],diameter_mm,verified_only=verified_only)[0]


@lru_cache(maxsize=1)
def _default():
    return WideLibrary()


def resolve(x_mm,y_mm,diameter_mm,*,verified_only=True):
    """Research only. An exact failed replay is always rejected."""
    return _default().resolve(x_mm,y_mm,diameter_mm,verified_only=verified_only)
