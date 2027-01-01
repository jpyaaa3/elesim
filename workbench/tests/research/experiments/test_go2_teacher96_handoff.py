from dataclasses import make_dataclass
from types import SimpleNamespace

import numpy as np
import pytest

from workbench.research.experiments.go2_teacher96_handoff import ContactObserver, Landing, RestartTransfer
from workbench.research.experiments.go2_teacher96_live import Controller, hook


def feedback(load, heights):
    obs = np.zeros(52)
    obs[0] = -.8
    obs[12:16] = load
    obs[42::3] = heights
    return obs


def test_restart_requires_fresh_diagonal_and_filters_chatter():
    gate = RestartTransfer()
    obs = feedback([80, 80, 20, 20], [.022]*4)
    full = np.ones(4, dtype=bool)
    assert gate.update(obs, "walk", full)
    stand = obs.copy()
    stand[:3] = 0
    for diagonal in ([0, 3], [1, 2]):
        assert not gate.update(stand, "settle", full)
        assert not gate.update(obs, "walk", full)
        x = obs.copy()
        x[12+np.array(diagonal)] = 0.
        for _ in range(5):
            assert not gate.update(x, "walk", x[12:16] > 5)
        assert not gate.update(obs, "walk", full)
        for _ in range(6):
            assert not gate.update(x, "walk", x[12:16] > 5)
        partial = full.copy()
        partial[diagonal[1]] = False
        assert not gate.update(obs, "walk", partial)
        assert gate.update(obs, "walk", full)
        assert gate.update(x, "walk", ~full)


@pytest.mark.parametrize("first", [[0, 3], [1, 2]])
def test_restart_cycle_requires_both_diagonals_and_returns_on_release(first):
    gate = RestartTransfer(one_cycle=True)
    obs = feedback([80, 80, 20, 20], [.022]*4)
    full = np.ones(4, dtype=bool)
    assert gate.update(obs, "walk", full)
    stand = obs.copy()
    stand[:3] = 0.
    for _ in range(2):
        assert not gate.update(stand, "settle", full)
        for n, pair in enumerate((first, [1-first[0], 5-first[1]], first)):
            x = obs.copy()
            x[12+np.array(pair)] = 0.
            for _ in range(6):
                assert gate.update(x, "walk", x[12:16] > 5) == (n > 0)
            assert gate.update(obs, "walk", full)
        assert not gate.update(x, "walk", x[12:16] > 5)
        assert not gate.update(obs, "walk", full)


def test_contacts_change_after_a_receiving_foot_has_loaded():
    estimator = ContactObserver()
    for k in range(10):
        # FR has its first impact in the last sample, not two confirmations.
        obs = feedback([121, 20 if k == 9 else 0, 0, 31], [.022, .022, .130-k*.006, .022])
        estimator.observe(k, obs, "walk")
    support = np.array([1, 0, 0, 1], dtype=bool)
    p = estimator.forecast(support, np.array([29, 0, 0, 26]))
    np.testing.assert_array_equal(p.contacts[:, 0], support)
    assert p.touchdown[1] < p.touchdown[2]
    assert p.release[3] > p.touchdown[1] and p.release[0] > p.touchdown[2]
    assert np.all(p.contacts.sum(axis=0) >= 2)
    T = make_dataclass("T", ["contacts", "footholds_world", "preview_footholds_world"])
    sample = T(np.tile(support[:, None], (1,12)), np.ones((4,3)), None)
    new = p.apply(sample)
    assert new.contacts[1, -1] and not sample.contacts[1, -1]
    assert new.preview_footholds_world[2, 2] == pytest.approx(.022)
    sample.contacts[1, 0] = True
    with pytest.raises(ValueError, match="measured"):
        p.apply(sample)


def test_placement_uses_latched_world_target_and_preserves_d2():
    observer = ContactObserver()
    finish = SimpleNamespace(leg=2, swing_ticks=12, step=3, targets=np.arange(12.).reshape(4,3))
    target = Landing.read(finish)
    finish.targets[:] = 0
    obs = feedback([60, 70, 12, 60], [.022]*4)
    observer.observe(0, obs, "place_RL", target)
    p = observer.forecast([True, True, False, True], np.array([6,6,0,6]))
    np.testing.assert_array_equal(p.footholds[2], [6,7,8])
    assert p.touchdown[2] == 5 and p.contacts[2].sum() == 7
    assert not observer.request(np.ones(6), True).any()
    with pytest.raises(ValueError, match="contiguous"):
        observer.observe(2, obs, "place_RL")


def test_authority_and_frozen_limits():
    observer = ContactObserver()
    obs = feedback([100, 0, 0, 55], [.023]*4)
    for k in range(10):
        observer.observe(k, obs, "walk")
    # MPPI contact preview must not change the common wrench limits.
    u = observer.request(np.full(6, 25.), False)
    np.testing.assert_allclose(u, [4., 4., 6., .8, .8, .6])
    assert not observer.request(np.full(6, 25.), True).any()
    obs[:3] = 0
    observer.observe(10, obs, "walk")
    assert not observer.request(np.ones(6), False).any()


def test_rising_toe_is_not_a_touchdown_even_after_a_short_previous_swing():
    observer = ContactObserver()
    for k in range(23):
        obs = feedback([120, 0, 0, 40], [.022, .022, .022 + .004*k, .022])
        observer.observe(k, obs, "walk")
    p = observer.forecast([True, False, False, True], np.array([20,0,0,18]))
    assert p.touchdown[2] > p.touchdown[1] >= 2
    assert p.release[0] > p.touchdown[2]


def test_probe_copies_only_current_finish_and_restores_hook(monkeypatch):
    import sys
    class Base:
        def command(self, x):
            return x
    actor = Controller({"local_begin":0, "local_end_exclusive":12},"high",None)
    actor.use_handoff()
    monkeypatch.setitem(sys.modules,"go2_compound_finish",SimpleNamespace(LoadedFinish=Base))
    command = Base.command
    base = Base()
    with hook(SimpleNamespace(HeldTrace=object), SimpleNamespace(RobustControl=object), actor):
        assert base.command(3) == 3
        assert actor.finish is base
    assert Base.command is command


def test_isolated_panel_queue_keeps_restart_and_regular_controls_separate(tmp_path, monkeypatch):
    from workbench.research.support import go2_teacher96_bench as bench
    (tmp_path/"go2-gen2-gpu1.lock").touch()
    monkeypatch.setattr(bench, "TOP", tmp_path)
    monkeypatch.setattr(bench.shutil, "disk_usage", lambda p: SimpleNamespace(free=32*2**30))
    monkeypatch.setattr(bench.subprocess, "check_output", lambda cmd, **kw: bench.GPU)
    events = []
    monkeypatch.setattr(bench, "capture_inputs", lambda: events.append("inputs"))

    def execute(name, key, ranks):
        events.append((name, key, ranks))
        if name == "a" and key.startswith("transition"):
            raise ValueError("simulated failed panel")

    monkeypatch.setattr(bench, "execute", execute)
    panels = {"a":["24"], "b":["36"], "c":["7", "28"]}
    with pytest.raises(SystemExit, match="transition-handoff-a"):
        bench.handoff_panels(panels, "handoff", 2, True)
    assert events[0] == "inputs" and len(events) == 6
    assert set(events[1:]) == {
        ("a", "transition-handoff-a", "24"), ("a", "live-handoff-a", "24"),
        ("b", "transition-handoff-b", "36"), ("b", "live-handoff-b", "36"),
        ("c", "live-handoff-c", "7,28")}


def test_realized_wrench_choices_and_swing_deadline(monkeypatch):
    from workbench.research.experiments import go2_teacher96_action as a
    from workbench.research.experiments.go2_teacher96_handoff import limited_mppi
    def projection(u, *args, **kw):
        # The teacher asks for forward force. Only negative force is effective.
        fx = min(u[0], 0.)
        return SimpleNamespace(active=[True], delta=np.zeros(12),
                               achieved=np.r_[fx, np.zeros(5)])
    monkeypatch.setattr(a, 'project_action', projection)
    state = feedback([80, 0, 0, 50], [.022]*4)
    mask = np.array([1, 0, 0, 1], bool)
    contacts = np.tile(mask, (12, 1))
    contacts[2:] = ~mask
    plan = dict(preview=dict(contacts=contacts), yaw_inertia=.5)
    args = (state, None, 'walk', np.zeros(50))
    request = np.r_[4., np.zeros(8)]
    chosen = limited_mppi(request, args, dict(allowed=mask), plan, 0, 20.)
    decision, = plan['limited']
    assert decision['horizon'] == 2 and chosen[0] == -4.
    assert decision['cost'] < decision['nominal_cost']
    with pytest.raises(ValueError):
        limited_mppi(request, args, dict(allowed=mask), plan, 2, 20.)
