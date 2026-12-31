"""Checked offline command lookup. No Pilot import, policy activation or motor I/O."""
from argparse import ArgumentParser
from functools import lru_cache
import hashlib
import json
from pathlib import Path

import numpy as np

from . import geometry
from .blend import blend, validate, TICKS
from .reuse import d100, digest
from .tolerance import _profile, _verify


def read(path):
    return json.loads(Path(path).read_text())


def command_hash(commands):
    return hashlib.sha256(np.asarray(commands, dtype='<f8').tobytes()).hexdigest()


def anchor_lanes(index, report, cases):
    """Events are measured on the *aligned* inputs, never inferred from labels."""
    spec, replay = read(index), read(report)
    if spec['input_sha256'] != digest(index.with_suffix('.npz')):
        raise ValueError('Batch hash mismatch')
    results = _verify(spec, replay, False, _profile(replay))
    if replay['urdf_sha256'] != geometry.MANIFEST['required_physics']['model_sha256']:
        raise ValueError('Unexpected reference model')
    paths, ticks = [], []
    with np.load(index.with_suffix('.npz'), allow_pickle=False) as data:
        for case in cases:
            hits = [r for r in spec['rows'] if r.get('lane') is not None
                    and r.get('method') in ('same_q','anchor')
                    and np.allclose(case['q_deg'], r['q_deg'], rtol=0, atol=1e-9)
                    and case['feature']==r['feature'] and case['root']==r['root']
                    and np.allclose(case['xy_mm'], r['xy_mm'], rtol=0, atol=1e-5)]
            if hits and all(h['method']=='anchor' for h in hits):
                if sorted(r['rank'] for r in hits)!=[0,1,2]:
                    raise ValueError('Missing endpoint verification replicas')
                if not all(results[r['lane']]['success'] and not results[r['lane']]['would_abort']
                           and results[r['lane']]['best_hold_s']>=5
                           and np.array_equal(data['commands'][r['lane']],data['commands'][hits[0]['lane']])
                           and np.allclose(data['xy_mm'][r['lane']],case['xy_mm'],rtol=0,atol=1e-5)
                           for r in hits):
                    raise ValueError('Inconsistent endpoint replay replicas')
                hits = [r for r in hits if not r['rank']]
            if len(hits) != 1:
                raise ValueError('Missing or duplicated anchor')
            lane = hits[0]['lane']
            r = results[lane]
            if not (r['success'] and r['best_hold_s'] >= 5 and not r['would_abort']
                    and np.allclose(data['xy_mm'][lane], case['xy_mm'], atol=1e-5, rtol=0)):
                raise ValueError('Unverified nominal endpoint')
            paths.append(validate(data['commands'][lane]))
            g, c = r['grasp_tick'], r['clearance_tick']
            events = [0, r['first_both_tick'], min(g,c), max(g,c), r['hold_start_tick'], len(TICKS)-1]
            if min(np.diff(events)) < 0:
                raise ValueError('Ambiguous order of physical events')
            ticks.append(events)
    return np.array(paths), ticks, _profile(replay)


def as_bank(index, report, cases):
    paths, ticks, profile = anchor_lanes(index, report, cases)
    vertices = [r['q_deg'] for r in cases]
    if (len(vertices) != 3 or geometry.signed_area(vertices) <= 0
            or min(np.diff(np.array(vertices)[:,0])) <= 0):
        raise ValueError('Expected three positively oriented anchors ordered by proximal bend')
    diameter = read(index)['diameter_mm']
    ids = [r['case_id'] for r in cases]
    if diameter == 100. and not np.allclose(paths, d100(), atol=5e-15, rtol=0):
        raise ValueError('Released D100 anchors changed')
    return dict(diameter_mm=diameter,vertices=vertices,case_ids=ids,paths=paths,profile=profile,
                contacts=[{k:r[k] for k in ('xy_mm','root','feature','mu_min')} for r in cases],
                events=np.median(ticks,axis=0).tolist(),measured_ticks=ticks,
                input_sha256=digest(index),replay_sha256=digest(report))


def write_bank(dst, bank):
    meta = {k:v for k,v in bank.items() if k != 'paths'}
    with dst.open('xb') as f:
        np.savez_compressed(f, paths=bank['paths'], meta=json.dumps(meta, allow_nan=False))
    return dict(name=dst.name, sha256=digest(dst))


def read_bank(path, expected):
    if digest(path) != expected:
        raise ValueError('Anchor file checksum mismatch')
    with np.load(path,allow_pickle=False) as z:
        bank = json.loads(str(z['meta']))
        bank['paths'] = np.stack([validate(p) for p in z['paths']])
    if len(bank['paths']) != 3:
        raise ValueError('Expected exactly three anchors per diameter')
    return bank


def publish(directory, kernel, banks):
    if len(banks)<2 or any(b['profile'] != banks[0]['profile'] for b in banks[1:]):
        raise ValueError('Different benchmark conditions or insufficient anchors')
    if np.any(np.diff([b['diameter_mm'] for b in banks])<=0):
        raise ValueError('Training diameters must increase')
    directory.mkdir(parents=True,exist_ok=False)
    normalized = geometry.load_kernel(kernel)
    (directory/'kernel.js').write_text(normalized)
    records = [write_bank(directory/f"d{bank['diameter_mm']:g}.npz", bank) for bank in banks]
    spec = dict(schema='elesim-offline-hug-v1',banks=records,
                kernel_sha256=digest(directory/'kernel.js'),dt_s=.01,
                coordinates='solver x,y,D mm; q3,q4 total deg; commands linear m, roll rad, bends rad/node')
    (directory/'banks.json').write_text(json.dumps(spec,indent=2,allow_nan=False)+'\n')


class Library:
    """Exact contact solve and moving C-band chart. A solution is a candidate."""

    def __init__(self, directory, *, method='phase', load_evidence=True):
        self.directory = Path(directory)
        spec = read(self.directory/'banks.json')
        self.kernel = geometry.load_kernel(self.directory/'kernel.js')
        if (spec['schema'] != 'elesim-offline-hug-v1' or spec['dt_s'] != .01
                or spec['kernel_sha256'] != hashlib.sha256(self.kernel.encode()).hexdigest()):
            raise ValueError('Unsupported library or altered geometry')
        self.banks = [read_bank(self.directory/r['name'],r['sha256']) for r in spec['banks']]
        self.ds = np.array([s['diameter_mm'] for s in self.banks])
        if len(self.ds)<2 or not np.all(np.diff(self.ds)>0):
            raise ValueError('Need increasing endpoint diameters')
        self.method = method
        self.evidence = {}
        if load_evidence and (self.directory/'samples.json').exists():
            table = read(self.directory/'samples.json')
            if (table['schema'] != 'offline-hug-samples-v1'
                    or table['banks_sha256'] != digest(self.directory/'banks.json')):
                raise ValueError('Sample evidence belongs to a different bank')
            for r in table['samples']:
                self.evidence.setdefault((r['diameter_mm'], r['method']), []).append(r)

    @lru_cache(maxsize=64)
    def bracket(self, diameter_mm):
        if not self.ds[0] <= diameter_mm <= self.ds[-1]:
            raise ValueError('outside_diameter_interval')
        i = int(np.searchsorted(self.ds[1:],diameter_mm))
        lo, hi = self.banks[i:i+2]
        v = geometry.band_vertices(diameter_mm,lo['vertices'],hi['vertices'],
                                   self.ds[i],self.ds[i+1],kernel=self.kernel)
        return lo,hi,v

    @lru_cache(maxsize=64)
    def _limits(self, diameter):
        from .transfer import limits
        return limits(diameter,.25,1.,self.kernel)

    def generate(self, contact, diameter_mm, *, method=None):
        lo,hi,v = self.bracket(diameter_mm)
        method = method or self.method
        baseline = method in ('d100','relief')
        commands, info = blend('d100' if baseline else method,contact['q_deg'],diameter_mm,lo,hi,v)
        if baseline or (diameter_mm == 100 and lo['diameter_mm'] == 100):
            if lo['diameter_mm'] != 100.:
                raise ValueError('D100 control requires the original lower bank')
            # Frozen D100 controls were formed directly from exact lattice
            # fractions. Re-solving for them can perturb a boundary command.
            if 'weights' in contact:
                w = np.asarray(contact['weights'],dtype=float)
                if w.shape != (3,) or not np.allclose(w,info['lower_weights'],atol=1e-10,rtol=0):
                    raise ValueError('Inconsistent D100 lattice weights')
                commands = np.tensordot(w,lo['paths'],axes=1)
                info.update(weights=w.tolist()+[0.]*3, lower_weights=w.tolist())
            if method == 'relief':
                from .transfer import transfer
                limits = self._limits(diameter_mm)
                commands = transfer(commands,*limits)
                info.update(method=method,limits=limits)
        return validate(commands), info

    def resolve_many(self, xy_mm, diameter_mm, *, verified_only=False):
        """One inverse solver invocation per diameter. Preserve the input order."""
        xy = np.asarray(xy_mm,dtype=float)
        if xy.ndim != 2 or xy.shape[1] != 2:
            raise ValueError('Expected solver XY pairs')
        if not len(xy):
            return []
        d = float(diameter_mm)
        if not self.ds[0] <= d <= self.ds[-1] or not np.isfinite(xy).all():
            return [self.resolve(x,y,d,verified_only=verified_only) for x,y in xy]
        groups = geometry.inverse_many(xy.tolist(),d,kernel=self.kernel)
        return [self._resolve(x,y,d,verified_only=verified_only,hits=contacts)
                for (x,y),contacts in zip(xy,groups,strict=True)]

    def resolve(self,x_mm,y_mm,diameter_mm, *, verified_only=False):
        return self._resolve(x_mm,y_mm,diameter_mm,verified_only=verified_only,hits=None)

    def _resolve(self,x_mm,y_mm,diameter_mm, *, verified_only, hits):
        """An out-of-domain request carries a reason and no command array."""
        x,y,d = map(float,(x_mm,y_mm,diameter_mm))
        out = dict(xy_mm=[x,y], diameter_mm=d, method=self.method, commands=None, available=False,
                   training_diameters_mm=self.ds.tolist(), geometric_validity=None,
                   validation='unverified', replayed=False, simulation_only=True,
                   support=dict(interpolation_mm=[float(self.ds[0]),float(self.ds[-1])],
                                endpoint_replays_mm=[b['diameter_mm'] for b in self.banks
                                                     if b.get('replay_sha256')],
                                fixed_sample_diameters_mm=sorted(d for d,m in self.evidence if m==self.method),
                                scope='exact simulated locations only'))
        if not np.isfinite([x,y,d]).all():
            return dict(out, reason='nonfinite_input')
        try:
            lo,hi,_ = self.bracket(d)
        except ValueError as exc:
            return dict(out,reason=str(exc))
        if hits is None:
            hits = geometry.inverse([x,y],d,kernel=self.kernel)
        out['geometric_validity'] = bool(hits)
        if not hits:
            return dict(out,reason='no_admissible_C_contact')
        rejected,valid = [],[]
        for c in hits:
            try:
                cmd,info = self.generate(c,d)
            except ValueError as exc:
                rejected.append(str(exc))
                continue
            valid.append((c,cmd,info))
        if not valid:
            return dict(out,reason=rejected[0],rejected=rejected,contacts=hits)
        if len(valid)>1:
            return dict(out,reason='ambiguous_contact',contacts=[v[0] for v in valid])
        c,cmd,info = valid[0]
        active = [bank['diameter_mm'] for bank,w in zip((lo,hi),(info['lower_weights'],info['upper_weights']))
                  if any(w)]
        out.update(info, used_diameters_mm=active, q_deg=c['q_deg'], contact=c, dt_s=.01,
                   validation='inside_chart_unverified')
        # An exact replay is evidence for this single point, not a ball about it.
        for r in self.evidence.get((d,self.method),[]):
            if (np.linalg.norm(np.asarray(r['xy_mm'])-[x,y]) < 1e-7
                    and r['root']==c['root'] and r['feature']==c['feature']
                    and np.linalg.norm(np.asarray(r['q_deg'])-c['q_deg'])<1e-7):
                # The solver can return the correct root with a few ulps of
                # residual. Replay claims require the actual source commands.
                path, meta = self.generate(r,d)
                if command_hash(path) != r['commands_sha256']:
                    return dict(out,reason='command_provenance_mismatch')
                cmd = path
                out.update(meta, q_deg=r['q_deg'], validation='fixed_body_replay',replayed=True,
                           success=r['success'], evidence=r)
                if not r['success']:
                    return dict(out,reason='failed_replay_'+r['reason'])
                break
        if not out['replayed']:
            for bank in (lo,hi):
                if bank['diameter_mm'] != d or not bank.get('replay_sha256'):
                    continue
                for j,contact in enumerate(bank['contacts']):
                    if (np.array_equal(cmd,bank['paths'][j])
                            and np.linalg.norm(np.subtract(contact['xy_mm'],[x,y])) < 1e-7
                            and (contact['root'], contact['feature']) == (c['root'], c['feature'])):
                        out.update(validation='fixed_body_anchor',replayed=True,success=True,
                                   evidence=dict(case_id=bank['case_ids'][j],
                                                 report_sha256=bank['replay_sha256']))
        if verified_only and not out['replayed']:
            return dict(out,reason='no_exact_replay')
        return dict(out,commands=cmd,available=True,reason='ok')


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument('directory',type=Path)
    p.add_argument('x_mm',type=float)
    p.add_argument('y_mm',type=float)
    p.add_argument('diameter_mm',type=float)
    p.add_argument('--method',default='phase')
    p.add_argument('--verified-only', action='store_true')
    p.add_argument('--output',type=Path)
    a = p.parse_args()
    data = Library(a.directory,method=a.method).resolve(a.x_mm,a.y_mm,a.diameter_mm, verified_only=a.verified_only)
    path = data.pop('commands')
    print(json.dumps(data,indent=2))
    if path is not None and a.output:
        with a.output.open('xb') as f:
            np.savez_compressed(f,commands=path,info=json.dumps(data))
    return 0 if data['available'] else 2


if __name__ == '__main__':
    raise SystemExit(main())
