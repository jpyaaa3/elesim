"""Isolated public experiment. Fit a separate response for placement number two."""
from contextlib import contextmanager

import numpy as np

if __package__:
    from . import go2_robust_context as ctx
else:
    import go2_robust_context as ctx


BASE_DECISIONS = ctx.DECISIONS
BASE_SHAPE = ctx.SHAPE
BASE_HEAD = ctx.head
DECISIONS = (*BASE_DECISIONS, 'place_second')
SHAPE = (len(ctx.FAMILIES)*len(DECISIONS), len(ctx.FEATURES))


def expand(weights):
    if weights.shape != BASE_SHAPE:
        raise ValueError('wrong input dimensions')
    rows = weights.reshape(len(ctx.FAMILIES), len(BASE_DECISIONS), -1)
    return np.concatenate((rows, rows[:,4:5]), axis=1).reshape(SHAPE)


def head(ch, features):
    if ctx.DECISIONS != DECISIONS:
        raise RuntimeError('not in placement study')
    # BASE_HEAD validates the placement counter, side, and command family.
    # It calculates the family stride from the active DECISIONS tuple.
    index = BASE_HEAD(ch, features)
    if ch==4 and features[-4]==.5:
        return index-4+len(BASE_DECISIONS)
    return index


@contextmanager
def active():
    if ctx.VERSION!=3 or ctx.head is not BASE_HEAD or ctx.SHAPE!=BASE_SHAPE:
        raise RuntimeError('unexpected context schema')
    state = ctx.VERSION, ctx.DECISIONS, ctx.SHAPE, ctx.head
    try:
        ctx.VERSION, ctx.DECISIONS, ctx.SHAPE, ctx.head = 'second-placement-v1', DECISIONS, SHAPE, head
        yield
    finally:
        ctx.VERSION, ctx.DECISIONS, ctx.SHAPE, ctx.head = state
