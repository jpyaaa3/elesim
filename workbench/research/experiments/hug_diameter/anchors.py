"""Re-select after a reset failure and reuse only identical, completed anchors."""
from argparse import ArgumentParser
import json
from pathlib import Path

from ..hug_c.triangle import select
from ..hug_pipeline.contracts import canonical, save, sha, verify_files
from ..hug_pipeline.coordinator import Coordinator, lock


def select_stable(probe, output):
    """Existing raster objective restricted to the post-restore stable subset."""
    rows = json.loads(probe.read_text())['rows']
    robust = [r for r in rows if r['static_ready'] and len(r['restored']) >= 2 and
              all(t['admitted'] for t in r['restored'])]
    _, report = select(robust, 1., seed=42)
    if output.exists():
        raise FileExistsError(output)
    save(output, sorted(report['vertices_total_deg']))


class Anchors(Coordinator):
    """Keep prior studies immutable, including the original failed vertex.

    The pipeline normally hashes absolute working paths as stage inputs. Pass
    the original root back to the verifier when a case is reused in place.
    """
    prior = None

    def stage(self, key, kind, **kwargs):
        if self.prior is None or kind not in ('reverse','ppo-plan','check','train','policy','replay'):
            return super().stage(key, kind, **kwargs)
        old = self.prior.state['stages'].get(key)
        if not old or old['status'] != 'complete':
            return super().stage(key, kind, **kwargs)
        for k in ('shared_context','mapper_sha256','seed','budgets','reverse_planner','guided_ga','verified_stop'):
            if self.plan[k] != self.prior.plan[k]:
                raise ValueError('Incompatible anchor source: ' + k)
        original = dict(root=str(self.prior.root), kind=kind, **kwargs)
        root, output = self.prior.root, Path(old['output'])
        if (old['input_sha256'] != canonical(original) or not old['artifacts']
                or not output.resolve().is_relative_to(root/'stages'/key)):
            raise ValueError('Stage provenance mismatch: ' + key)
        verify_files(output, old['artifacts'])
        entry = dict(old, reused_from=str(root), origin_plan_sha256=sha(root/'plan.json'))
        if key in self.state['stages'] and self.state['stages'][key] != entry:
            raise ValueError('Anchor reuse would overwrite a stage')
        self.state['stages'][key] = entry
        self.write()
        return output


def main():
    p = ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='command', required=True)
    s = sub.add_parser('select')
    s.add_argument('probe', type=Path)
    s.add_argument('output', type=Path)
    r = sub.add_parser('run')
    r.add_argument('root', type=Path)
    r.add_argument('--prior',type=Path)
    r.add_argument('--stop-after',choices=('teachers','aligned','anchors'),default='aligned')
    args = p.parse_args()
    if args.command == 'select':
        return select_stable(args.probe,args.output)
    with lock(args.root):
        runner = Anchors(args.root)
        if args.prior:
            runner.prior = Coordinator(args.prior)
            if args.stop_after != 'teachers' and runner.prior.state['status']=='running':
                raise ValueError('Wait until the other anchor training has finished')
        runner.run(args.stop_after)
        runner.state.update(status='diagnostic_stop',stopped_after=args.stop_after)
        runner.write()


if __name__ == '__main__':
    main()
