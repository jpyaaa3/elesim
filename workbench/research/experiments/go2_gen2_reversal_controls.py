"""Bind prior and disabled actors to the exact G500 reversal clock."""
if __package__:
    from . import go2_gen2_phase_controls as controls
    from . import go2_gen2_phase_reversal as reversal
else:
    import go2_gen2_phase_controls as controls
    import go2_gen2_phase_reversal as reversal


WEIGHTS = controls.WEIGHTS
BATCHES = controls.BATCHES
ACTORS = controls.ACTORS


def expand(public, weights, *, batch):
    rows = controls.expand(public, weights, batch=batch)
    return [dict(row, **reversal.commands(row)) for row in rows]


def check_role(case, label):
    return controls.check_role(reversal._strip(case), label)


def check_panel(trials, *, batch=None):
    controls.check_panel([reversal._strip(row) for row in trials], batch=batch)
