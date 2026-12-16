from __future__ import annotations

import csv

from elesim_pilot.observability.camera_metrics import (
    CameraMetricsLogger,
    env_run_id,
)


def test_explicit_run_id_has_priority(monkeypatch) -> None:
    monkeypatch.setenv("ELESIM_RUN_ID", "from-env")
    assert env_run_id("explicit") == "explicit"
    assert env_run_id() == "from-env"


def test_camera_loss_counts_and_preview_columns(tmp_path) -> None:
    logger = CameraMetricsLogger(run_id="camera", log_dir=tmp_path)
    logger.sample(target_visible=True, u_err=0.1, v_err=-0.1, wall_time_s=0.0)
    logger.sample(target_visible=False, wall_time_s=0.05)
    logger.sample(target_visible=False, wall_time_s=0.10)
    logger.sample(target_visible=True, gait_phase=0.25, preview_term_u=0.01, wall_time_s=0.15)
    logger.sample(target_visible=False, wall_time_s=0.20)
    logger.close()

    with (tmp_path / "camera_camera.csv").open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    assert [int(row["target_lost_frame_count"]) for row in rows] == [0, 1, 2, 2, 3]
    assert [int(row["target_lost_event_count"]) for row in rows] == [0, 1, 1, 1, 2]
    assert float(rows[3]["gait_phase"]) == 0.25
    assert float(rows[3]["preview_term_u"]) == 0.01
