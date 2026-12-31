"""Derive sealed offline job arguments from an immutable condition list.

These are arguments for the installation diagnostics launcher, never shell
fragments supplied by trial data. The real UI pair is guarded independently.
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path

from .go2_compound_registry import digest
from .go2_repair_evaluation import PIN

REG='/trial/checks/novel.json'
TRANSFER=('reserve','bearing')


def jobs(registration,transfer):
    if transfer not in TRANSFER:
        raise ValueError('Unrecognized transfer controller')
    args={}
    def add(label,script,*argv):
        if label in args:
            raise ValueError('Duplicate label')
        args[label]=[script+'.py',*list(map(str,argv))]
    entries=defaultdict(list)
    for p in registration['pivot']:
        entries[(p['mu'],p['motion'])].append(p['seed'])
    if len(entries)!=2 or sum(map(len,entries.values()))!=4:
        raise ValueError('Missing pivot condition')
    for i,((mu,n),seeds) in enumerate(entries.items(),1):
        tag=f'novel{i}'
        add('pivot'+str(i)+'New','go2_repair_pivot','--tag',tag,
            '--paths','gated,direct,delayed,hold,repair,reject,handoff',
            '--seeds',','.join(map(str,seeds)),'--mu',mu,'--motion',n,'--film','--out','/out')
    for tag in ('manualFinal','manualNovel'):
        options=['--paths','span'] if tag=='manualFinal' else ['--paths','mixed','span','--novel',REG]
        add(tag,'go2_repair_home_manual','--out','/out/'+tag,'--spread','.15',
            '--capture','--prepare','--film',*options)
    for tag in ('solo_manual','solo_novel'):
        add(tag,'go2_compound_trial','--boot','--plan',f'/trial/sealed/{tag}.json','--out','/out/'+tag)
    add('xfer_novel','go2_repair_transfer','--out','/out/xfer_novel','--novel',REG,
        '--paths','mpc','mixed','retained','catch','--forward-power','4.5','--film')
    script='go2_repair_transfer_bearing' if transfer=='bearing' else 'go2_repair_transfer_reach'
    options=[] if transfer=='bearing' else ['--paths',transfer]
    add('xfer_novel_final',script,'--out','/out/xfer_novel_final','--novel',REG,*options,'--film')
    return args


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('transfer',choices=TRANSFER)
    args=p.parse_args()
    registration=args.root/'checks/novel.json'
    if digest(registration)!=PIN:
        raise ValueError('Different registration')
    document=dict(transfer=args.transfer,jobs=jobs(json.loads(registration.read_text()),args.transfer),
                  full_ui=[['taskOff','false'],['taskOn','true']])
    with (args.root/'checks/jobs.json').open('x') as f:
        json.dump(document,f,indent=1,allow_nan=False)
        f.write('\n')


if __name__=='__main__':
    main()
