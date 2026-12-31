from __future__ import annotations

import math
import tempfile
import unittest
from pathlib import Path

from workbench.research.analysis.analyze_walking_metrics import _nearest_merge, effective_visibility_flags, evaluate_pitch_trim, summarize_run, _visibility_lost_counts


class AnalyzeWalkingMetricsTests(unittest.TestCase):
    def test_summarize_and_merge(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            log_dir = Path(td)
            run_id = "syn_run"
            walk_path = log_dir / f"{run_id}_walking.csv"
            cam_path = log_dir / f"{run_id}_camera.csv"
            walk_path.write_text(
                "wall_time_s,base_pitch,base_roll,tau_max_abs,tau_saturation_ratio,fall_flag\n"
                "0,0.1,0.05,5,0,0\n0.05,0.2,0,6,0.1,0\n", encoding="utf-8",
            )
            cam_path.write_text(
                "wall_time_s,target_visible,u_err,v_err,target_lost_frame_count,target_lost_event_count\n"
                "0,1,0.05,-0.02,0,0\n0.05,0,0.8,0.9,1,1\n", encoding="utf-8",
            )
            summary = summarize_run(run_id, log_dir, write_plots=False)
            self.assertAlmostEqual(summary["pitch_rms_deg"], math.degrees(math.sqrt(.025)))
            self.assertEqual(summary["target_lost_event_count"], 1)
            self.assertAlmostEqual(summary["v_rms"], .02)
            self.assertEqual(summary["camera_samples_deduped"], 1)

    def test_nearest_merge_pairs_by_time_and_excludes_stale_frames(self):
        walking = [{"wall_time_s": t} for t in (0., .05, .2)]
        camera = [{"wall_time_s": .05, "frame": 2}, {"wall_time_s": 0., "frame": 1}]
        merged = _nearest_merge(walking, camera)
        self.assertEqual([row["frame"] for row in merged], [1, 2])

    def test_evaluate_pitch_trim(self) -> None:
        before = {"pitch_rms_deg": 10.0, "u_rms": 0.1, "v_rms": 0.1, "visible_time_ratio": 0.9, "target_lost_event_count": 0, "fall_detected": False}
        after = {"pitch_rms_deg": 6.0, "u_rms": 0.11, "v_rms": 0.1, "visible_time_ratio": 0.88, "target_lost_event_count": 0, "fall_detected": False}
        ev = evaluate_pitch_trim(before, after)
        self.assertTrue(ev["pitch_trim_pass_30pct"])
        self.assertTrue(ev["overall_pass"])

    def test_new_fall_is_a_regression_even_with_lower_pitch(self):
        before = {"pitch_rms_deg": 10., "fall_detected": False}
        after = {"pitch_rms_deg": 6., "fall_detected": True}
        result = evaluate_pitch_trim(before, after)
        self.assertFalse(result["overall_pass"], result)
        self.assertFalse(result["no_fall_regression"], result)

    def test_existing_fall_is_not_new_but_still_fails_until_recovery(self):
        before = {"pitch_rms_deg": 10., "fall_detected": True}
        for fell in (True, False):
            with self.subTest(fell=fell):
                result = evaluate_pitch_trim(before, {"pitch_rms_deg": 6., "fall_detected": fell})
                self.assertTrue(result["no_fall_regression"])
                self.assertEqual(result["overall_pass"], not fell)

    def test_effective_visibility_rejects_frozen_tracker(self) -> None:
        rows = []
        for i in range(10):
            rows.append(
                {
                    "target_visible": 1,
                    "u_err": -0.36 if i >= 3 else -0.40 + 0.01 * i,
                    "v_err": 0.95,
                    "bbox_scale": 0.001,
                }
            )
        flags = effective_visibility_flags(rows, frozen_samples=3)
        self.assertEqual(flags[:3], [1, 1, 1])
        self.assertEqual(flags[3:5], [1, 1])
        self.assertEqual(flags[5:], [0] * 5)

    def test_visibility_lost_counts(self) -> None:
        flags = [1, 1, 1, 0, 0, 0]
        frames, events = _visibility_lost_counts(flags)
        self.assertEqual(frames, 3)
        self.assertEqual(events, 1)


if __name__ == "__main__":
    unittest.main()
