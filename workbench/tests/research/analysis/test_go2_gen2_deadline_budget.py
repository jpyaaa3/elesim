"""CPU-only accounting checks, with no evaluator input generation."""
from datetime import timedelta
import json

import pytest

from workbench.research.analysis import go2_gen2_deadline_budget as budget


NOW = budget.kst("2026-12-29T22:00:00+09:00")
PROJECTION = dict(boots=40, runs=216, ticks=238904, budget_s=17420)
PROTECTED = budget.Batch(40, 216, 238904)


def write(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content if isinstance(content, str) else json.dumps(content))


def trial(root, kit="v2-fit9961u0"):
    for name in ("fitnew-dr226101-all", "fitold-nom226101-all"):
        files = {f"{i}.npz":"pin" for i in range(16)}
        files.update({"example.credit.npz":"pin", "dr226101-v11.npz":"pin"})
        write(root/f"jobs-{name}/optimized/work/trials/receipt.json",
              dict(accepted=True, files=files))
    meta = root/"v2-deadline968"/kit
    write(meta/"intent.json", dict(started="2026-12-29T21:34:48+09:00", request="q"))
    write(meta/"result.json", dict(state="verified", code=0, request="q", review="r",
                                   finished="2026-12-29T21:39:54+09:00"))
    stamp = "2026-12-29T21:34:54+0900"
    write(root/kit/"run.log",
          f"registered fitnew-dr226101-all 24\nverified fitold-nom226101-all 358.06\n"
          f"{stamp}{stamp} dispatch fitnew-dr226101-all\n"
          f"verified fitnew-dr226101-all 294.08\nreplayed dr226101 0 10880 {'a'*64}\n"
          f"replayed nom226101 0 10880 {'b'*64}\n2026-12-29T21:39:54+09:00\n")
    return kit


def test_collection_is_not_a_second_dispatch(tmp_path):
    row = budget.observe(tmp_path, trial(tmp_path), NOW)
    assert row["dispatch_s"] == 300 and row["wall_s"] == 306
    assert row["paired"] and row["ticks"] is None
    assert (row["runs"], row["reused"], row["boots"]) == (16, 16, 1)


@pytest.mark.parametrize("damage", ["receipt", "request", "replay", "unfinished", "future"])
def test_incomplete_pairs_cannot_cut_the_budget(tmp_path, damage):
    kit = trial(tmp_path)
    log = tmp_path/kit/"run.log"
    at = NOW
    if damage == "receipt":
        write(tmp_path/"jobs-fitold-nom226101-all/optimized/work/trials/receipt.json", {"accepted":False})
    elif damage == "request":
        write(tmp_path/"v2-deadline968"/kit/"intent.json", {"request":"unrelated"})
    elif damage == "replay":
        log.write_text(log.read_text().replace("nom226101 0 10880", "nom226101 0 10879"))
    elif damage == "unfinished":
        log.write_text(log.read_text() + "more work")
    else:
        at = NOW - timedelta(minutes=30)
    row = budget.observe(tmp_path, kit, at)
    assert not row or not row["paired"]


def test_guard_uses_elapsed_window_once():
    wall = [dict(boots=1, runs=16, wall_s=405, ticks=None),
            dict(boots=1, runs=6, wall_s=322, ticks=4884)]
    assert budget.timings(wall) == (190, 325)
    assert PROTECTED.price() == 17420
    assert PROTECTED.price(*budget.timings(wall)) == 17600
    assert budget.Batch(1, 4, 13200).price(190, 325) == budget.Batch(1, 4, 13200).price()


def test_no_duplicate_registration_or_new_credit_for_reserves():
    rows = [dict(kit=kit, registered=NOW.isoformat(), seconds=5400,
                 trials=["flat", "climb", "undulation", "nom", "dr-r1", "dr-r2"])
            for kit in ("v2-fit9871u0", "v2-fit9961u0")]
    receipts = [dict(kit="v2-fit9961u0", paired=True)]
    fit = budget.fit_plan(rows, receipts)
    assert len(fit[0]) == 5 and len(fit[1]) == 6
    assert sum(b.ticks for lane in fit for _,b in lane) == 307200-21760
    assert budget.fit_plan(rows, receipts, fresh=True)[0][0][1].boots == 4
    extra = budget.fit_plan(rows, receipts, standby=True, fresh=True)
    assert extra[0][0][1].boots == 6
    assert sum(b.ticks for lane in extra for _,b in lane) == 307200


def test_board_boundary_and_no_mid_chain_overlap():
    batch = budget.Batch(1, 16, 12800, cap=3150)
    limit = budget.GPU2_END - timedelta(seconds=3270)
    for shift, board in ((-1, 2), (0, 1), (1, 1)):
        _, slots = budget.place(limit+timedelta(seconds=shift), [[], [("x", batch)]],
                                (190, 0), True)
        assert slots[0]["board"] == board
    lanes = [[("one",batch)], [("two",batch), ("spill",batch)]]
    end, slots = budget.place(limit-timedelta(seconds=1), lanes, (190, 0), True)
    assert [s["board"] for s in slots] == [1, 2, 1]
    assert slots[2]["start"] == slots[1]["end"]
    assert end < budget.place(limit-timedelta(seconds=1), lanes, (190, 0), False)[0]


def test_separate_validation_and_preservation_envelopes(tmp_path):
    est = budget.report(tmp_path, NOW, PROJECTION)["estimates"]
    full = est["상한 추가"]
    assert budget.kst(full["latest_freeze"]) + timedelta(seconds=17420, hours=2) == budget.DELIVERY
    assert full["slack_s"] < est["두 보드"]["slack_s"]
    assert est["GPU1 단독"]["gpu2_s"] == 0
    assert est["추가 블록과 상한"]["slack_s"] < full["slack_s"]
    assert full["schedule"][-1]["runs"] == 216
    assert [r["runs"] for r in full["schedule"][-4:]] == [64,64,4,216]
    assert all(budget.kst(s["end"]) < budget.GPU2_END for row in full["schedule"]
               for s in row["slots"] if s["board"] == 2)


def test_screening_credits_existing_controls_but_keeps_both_new_roles():
    controls = [dict(kit="v2-screen9942", runs=48, paired=False)]
    groups = dict(budget.stages([], controls, PROTECTED))
    assert sum(b.runs for lane in groups["1차 선별"] for _,b in lane) == 112
    assert sum(b.runs for lane in groups["1차 M2"] for _,b in lane) == 160


def test_require_explicit_timezone_and_supported_projection(tmp_path):
    with pytest.raises(ValueError):
        budget.kst("2026-12-30T08:55:00")
    with pytest.raises(ValueError):
        budget.report(tmp_path, NOW, dict(PROJECTION, budget_s=17320))


def test_packed_controls_preserve_evidence_and_do_not_merge_training():
    original = list(budget.stages([], [], PROTECTED, full=True, roles=4))
    revised = list(budget.paired_controls(original))
    before, after = [budget.forecast(NOW, work, (190,325), dual=False)["schedule"]
                     for work in (original, revised)]
    assert len(before) == len(after)
    for a, b in zip(before, after):
        assert (a['stage'],a['runs'],a['ticks']) == (b['stage'],b['runs'],b['ticks'])
        if 'M2' in a['stage'] or 'M3' in a['stage']:
            assert 4*b['boots'] == 3*a['boots']
            assert [s['runs'] for s in b['slots']] == [32,16,16]*2
        else:
            assert a['boots'] == b['boots']
    with pytest.raises(ValueError):
        list(budget.paired_controls(budget.stages([],[],PROTECTED,roles=5)))
