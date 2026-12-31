"""Diagnose long-swing landing error and the six historical late reverse stops."""
import argparse
from pathlib import Path

from .go2_compound_matrix import save, transitions, reversals, holdout
from .go2_repair_routes import fixed


def development():
    for c in transitions('trial'):
        short,key=c['name'][:5],c['key']
        if (short,key) in {('T00r1','WQ'),('T02r1','WQ'),('T07r0','WQ'),('T15r1','WE')}:
            for strategy,opt in [('lead',dict(landing_gain=.6)),('time',dict(speed=1.32))]:
                q=fixed({**c,'group':'T','name':c['name'].replace('trial','d6'+strategy)},'d6')
                q['event_stop'].update(**opt)
                yield q
        if ((key=='SE' and short in ('T12r1','T13r1','T14r1','T15r1','T17r1')) or
            (key=='SQ' and short in ('T21r1','T22r1','T23r1','T13r0','T16r0'))):
            yield rear(c,'T')
    for c in holdout(['trial']):
        if c['name'].startswith(('F1-','F4-')) and c['key'] in ('SE','SQ'):
            yield rear(c,'F')
    for c in reversals('trial'):
        if c['name'].startswith(('flip0','flip7')):
            yield rear(c,'flip')


def rear(c,group):
    return fixed(dict(c,name=c['name'].replace('trial','d6rear'),group=group,
                      reverse_stop=dict(mode='transfer',power=2.,short_swing=True),
                      reverse_turn=True),'d6')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    save(p.parse_args().root/'plans/stride6.json',development())
